import cv2
from ultralytics import YOLO

from config import (
    YOLO_CONF,
    YOLO_IOU,
    MIN_AREA,
    CLASS_A4,
    CLASS_BOX,
    A4_ASPECT_RATIO,
)
from utils import normalize_class_name


class YOLODetector:
    def __init__(self, model_path):
        self.model = YOLO(str(model_path))

    def enhance_for_detection(self, frame):
        return cv2.convertScaleAbs(frame, alpha=1.10, beta=12)

    def clip_box(self, x1, y1, x2, y2, w, h):
        x1 = max(0, min(int(x1), w - 1))
        y1 = max(0, min(int(y1), h - 1))
        x2 = max(0, min(int(x2), w - 1))
        y2 = max(0, min(int(y2), h - 1))

        if x2 <= x1:
            x2 = min(w - 1, x1 + 1)
        if y2 <= y1:
            y2 = min(h - 1, y1 + 1)

        return x1, y1, x2, y2

    def is_a4_class(self, name):
        norm = normalize_class_name(name)
        target = normalize_class_name(CLASS_A4)
        return norm == target or norm in ("a4", "a4paper", "paper", "a4纸", "a4zhi")

    def is_box_class(self, name):
        norm = normalize_class_name(name)
        target = normalize_class_name(CLASS_BOX)
        return (
            norm == target
            or norm in ("box", "carton", "parcel", "package", "kuaidi", "快递盒", "纸箱")
            or "box" in norm
            or "parcel" in norm
            or "package" in norm
        )

    def detect(self, frame):
        infer_frame = self.enhance_for_detection(frame)

        results = self.model.predict(
            infer_frame,
            conf=YOLO_CONF,
            iou=YOLO_IOU,
            verbose=False,
            max_det=30,
        )

        dets = []

        if len(results) == 0:
            return dets

        r = results[0]

        if r.boxes is None or len(r.boxes) == 0:
            return dets

        names = r.names
        H, W = frame.shape[:2]

        for box in r.boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
            x1, y1, x2, y2 = self.clip_box(x1, y1, x2, y2, W, H)

            bw = x2 - x1
            bh = y2 - y1
            area = bw * bh

            if area < MIN_AREA:
                continue

            dets.append(
                {
                    "cls_name": names[cls_id],
                    "conf": conf,
                    "xyxy": [x1, y1, x2, y2],
                    "center": ((x1 + x2) // 2, (y1 + y2) // 2),
                    "w": float(bw),
                    "h": float(bh),
                    "area": float(area),
                }
            )

        return dets

    def choose_best_a4(self, dets, image_shape):
        """
        关键修复：
        1. A4 必须严格符合 A4 长宽比
        2. A4 面积不能太小
        3. 不再随便 fallback 到最高置信度，防止盒子误当 A4
        """
        H, W = image_shape[:2]
        img_area = H * W

        candidates = [d for d in dets if self.is_a4_class(d["cls_name"])]

        if not candidates:
            return None

        best = None
        best_score = -1e18

        for d in candidates:
            bw = d["w"]
            bh = d["h"]

            long_side = max(bw, bh)
            short_side = min(bw, bh) + 1e-6
            aspect = long_side / short_side

            ratio_diff = abs(aspect - A4_ASPECT_RATIO)
            area_ratio = d["area"] / (img_area + 1e-6)

            # A4 比例必须接近 297/210
            if ratio_diff > 0.35:
                continue

            # A4 在图里一般不会极小，也不能几乎占满全图
            if area_ratio < 0.045 or area_ratio > 0.95:
                continue

            score = (
                d["conf"] * 1200.0
                - ratio_diff * 1800.0
                + area_ratio * 700.0
            )

            if score > best_score:
                best_score = score
                best = d

        return best

    def choose_best_box(self, dets, a4_det):
        """
        关键修复：
        1. box 必须是 box 类
        2. box 必须和 A4 有较大重叠
        3. box 面积不能大于 A4 太多，防止把 A4 当 box
        """
        candidates = [d for d in dets if self.is_box_class(d["cls_name"])]

        if not candidates:
            return None

        ax1, ay1, ax2, ay2 = a4_det["xyxy"]
        a4_area = max((ax2 - ax1) * (ay2 - ay1), 1)

        best = None
        best_score = -1e18

        for d in candidates:
            bx1, by1, bx2, by2 = d["xyxy"]
            bw = bx2 - bx1
            bh = by2 - by1
            barea = max(bw * bh, 1)

            area_ratio = barea / a4_area

            # 盒子应小于 A4 可见区域，允许一点检测误差
            if area_ratio < 0.03 or area_ratio > 0.95:
                continue

            inter_x1 = max(ax1, bx1)
            inter_y1 = max(ay1, by1)
            inter_x2 = min(ax2, bx2)
            inter_y2 = min(ay2, by2)

            inter_w = max(0, inter_x2 - inter_x1)
            inter_h = max(0, inter_y2 - inter_y1)
            inter_area = inter_w * inter_h

            overlap_to_box = inter_area / (barea + 1e-6)

            cx, cy = d["center"]
            inside_a4 = ax1 <= cx <= ax2 and ay1 <= cy <= ay2

            aspect = max(bw, bh) / (min(bw, bh) + 1e-6)
            aspect_penalty = max(0.0, aspect - 5.0) * 80.0

            # 盒子中心应在 A4 附近或内部，重叠越大越好
            score = (
                d["conf"] * 1200.0
                + overlap_to_box * 800.0
                + (300.0 if inside_a4 else 0.0)
                - abs(area_ratio - 0.35) * 400.0
                - aspect_penalty
            )

            if score > best_score:
                best_score = score
                best = d

        return best