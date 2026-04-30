import cv2
import numpy as np

try:
    from config import A4_SHORT_MM, A4_LONG_MM
except ImportError:
    A4_SHORT_MM = 210.0
    A4_LONG_MM = 297.0

from utils import pil_to_bgr, bgr_to_pil, draw_text_panel, mm_to_cm
from samples import predict_height_from_samples
from slot import classify_slot


def order_quad_points(pts):
    pts = np.asarray(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)

    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]
    ordered[2] = pts[np.argmax(s)]
    ordered[1] = pts[np.argmin(d)]
    ordered[3] = pts[np.argmax(d)]
    return ordered


def box_to_quad(xyxy):
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)


def clip_quad(quad, w, h):
    quad = np.asarray(quad, dtype=np.float32).copy()
    quad[:, 0] = np.clip(quad[:, 0], 0, float(w - 1))
    quad[:, 1] = np.clip(quad[:, 1], 0, float(h - 1))
    return quad


def calc_quad_size(quad):
    quad = order_quad_points(quad)
    top = np.linalg.norm(quad[0] - quad[1])
    right = np.linalg.norm(quad[1] - quad[2])
    bottom = np.linalg.norm(quad[2] - quad[3])
    left = np.linalg.norm(quad[3] - quad[0])
    w = (top + bottom) / 2.0
    h = (left + right) / 2.0
    return float(max(w, h)), float(min(w, h))


def bbox_from_quad(quad):
    quad = np.asarray(quad, dtype=np.float32)
    return (
        float(np.min(quad[:, 0])),
        float(np.min(quad[:, 1])),
        float(np.max(quad[:, 0])),
        float(np.max(quad[:, 1])),
    )


def bbox_area(b):
    x1, y1, x2, y2 = b
    return float(max(0.0, x2 - x1) * max(0.0, y2 - y1))


def bbox_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = bbox_area(a) + bbox_area(b) - inter + 1e-6
    return float(inter / union)


def bbox_expand(b, scale, w, h):
    x1, y1, x2, y2 = [float(v) for v in b]
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    nx1 = cx - bw * scale / 2.0
    ny1 = cy - bh * scale / 2.0
    nx2 = cx + bw * scale / 2.0
    ny2 = cy + bh * scale / 2.0

    return (
        max(0.0, nx1),
        max(0.0, ny1),
        min(float(w - 1), nx2),
        min(float(h - 1), ny2),
    )


def bbox_inside_ratio(inner, outer):
    ix1 = max(float(inner[0]), float(outer[0]))
    iy1 = max(float(inner[1]), float(outer[1]))
    ix2 = min(float(inner[2]), float(outer[2]))
    iy2 = min(float(inner[3]), float(outer[3]))

    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(bbox_area(inner), 1.0)

    return float(inter / area)


def clamp_quad_to_yolo_band(quad, local_xyxy, roi_w, roi_h, scale=1.10):
    band = bbox_expand(local_xyxy, scale, roi_w, roi_h)
    quad = np.asarray(quad, dtype=np.float32).copy()
    quad[:, 0] = np.clip(quad[:, 0], band[0], band[2])
    quad[:, 1] = np.clip(quad[:, 1], band[1], band[3])
    return clip_quad(quad, roi_w, roi_h)


def bbox_center(b):
    x1, y1, x2, y2 = b
    return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32)


def quad_area(quad):
    quad = order_quad_points(quad)
    return float(abs(cv2.contourArea(quad.astype(np.float32))))


def quad_angles(quad):
    quad = order_quad_points(quad)
    angles = []

    for i in range(4):
        p0 = quad[(i - 1) % 4]
        p1 = quad[i]
        p2 = quad[(i + 1) % 4]

        v1 = p0 - p1
        v2 = p2 - p1

        denom = np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6
        cos_value = np.dot(v1, v2) / denom
        angle = np.degrees(np.arccos(np.clip(cos_value, -1.0, 1.0)))
        angles.append(float(angle))

    return angles


def is_valid_quad(quad, roi_w, roi_h, local_xyxy, prefer_a4=False):
    if quad is None:
        return False

    quad = np.asarray(quad, dtype=np.float32)

    if quad.shape != (4, 2):
        return False

    if bool(np.any(np.isnan(quad))) or bool(np.any(np.isinf(quad))):
        return False

    quad = clip_quad(quad, roi_w, roi_h)
    ordered_quad = order_quad_points(quad).astype(np.float32)

    if not bool(cv2.isContourConvex(ordered_quad)):
        return False

    area = quad_area(quad)
    roi_area = float(roi_w * roi_h)

    if area < roi_area * 0.005:
        return False

    # A4 必须强绑定 YOLO 框，防止吸到白色桌面/背景外轮廓
    if prefer_a4:
        if area > roi_area * 0.82:
            return False
    else:
        if area > roi_area * 0.96:
            return False

    long_side, short_side = calc_quad_size(quad)

    if long_side < 25 or short_side < 18:
        return False

    aspect = long_side / (short_side + 1e-6)

    if prefer_a4:
        target = A4_LONG_MM / A4_SHORT_MM
        if abs(aspect - target) > 0.30:
            return False
    else:
        if aspect < 1.02 or aspect > 7.5:
            return False

    angles = quad_angles(quad)

    if min(angles) < 38:
        return False

    if max(angles) > 142:
        return False

    qb = bbox_from_quad(quad)
    yb = tuple(float(v) for v in local_xyxy)

    iou = bbox_iou(qb, yb)
    q_area = bbox_area(qb)
    y_area = max(bbox_area(yb), 1.0)
    area_ratio = q_area / y_area

    q_center = bbox_center(qb)
    y_center = bbox_center(yb)

    y_diag = max(
        float(
            np.linalg.norm(
                np.array([yb[2] - yb[0], yb[3] - yb[1]], dtype=np.float32)
            )
        ),
        1.0,
    )

    center_dist = float(np.linalg.norm(q_center - y_center) / y_diag)

    if prefer_a4:
        band = bbox_expand(yb, 1.12, roi_w, roi_h)
        inside_band = bbox_inside_ratio(qb, band)

        if iou < 0.52:
            return False

        if area_ratio < 0.72 or area_ratio > 1.08:
            return False

        if center_dist > 0.18:
            return False

        if inside_band < 0.92:
            return False
    else:
        if iou < 0.25:
            return False

        if area_ratio < 0.42 or area_ratio > 1.20:
            return False

        if center_dist > 0.35:
            return False

    return True


def preprocess_roi(roi):
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
    l = clahe.apply(l)

    enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)

    gray = cv2.bilateralFilter(gray, 9, 60, 60)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    gray = cv2.add(gray, tophat)
    gray = cv2.subtract(gray, blackhat)

    blur = cv2.GaussianBlur(gray, (0, 0), 1.2)
    sharp = cv2.addWeighted(gray, 1.8, blur, -0.8, 0)

    return sharp


def auto_canny(gray, sigma=0.35):
    median = float(np.median(gray))

    low = int(max(5, (1.0 - sigma) * median))
    high = int(min(255, (1.0 + sigma) * median))

    if high <= low:
        high = min(255, low + 50)

    return cv2.Canny(gray, low, high, apertureSize=3, L2gradient=True)


def build_brown_box_mask(roi):
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)

    mask_hsv_1 = cv2.inRange(hsv, (5, 35, 45), (38, 210, 245))
    mask_hsv_2 = cv2.inRange(hsv, (0, 22, 55), (48, 190, 235))
    mask_lab = cv2.inRange(lab, (45, 105, 120), (245, 150, 190))

    mask = cv2.bitwise_or(mask_hsv_1, mask_hsv_2)
    mask = cv2.bitwise_and(mask, mask_lab)

    white_like = cv2.inRange(hsv, (0, 0, 135), (180, 85, 255))
    mask[white_like > 0] = 0

    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    k11 = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k11, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k5, iterations=1)

    return mask


def build_white_a4_mask(roi):
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)

    # 白色 A4：保留亮度高、饱和度低、Lab 接近中性的区域
    mask_hsv_1 = cv2.inRange(hsv, (0, 0, 135), (180, 95, 255))
    mask_hsv_2 = cv2.inRange(hsv, (0, 0, 155), (180, 120, 255))
    mask_lab_1 = cv2.inRange(lab, (132, 108, 108), (255, 150, 150))
    mask_lab_2 = cv2.inRange(lab, (150, 112, 112), (255, 146, 146))

    mask_1 = cv2.bitwise_and(mask_hsv_1, mask_lab_1)
    mask_2 = cv2.bitwise_and(mask_hsv_2, mask_lab_2)
    mask = cv2.bitwise_or(mask_1, mask_2)

    # 去掉棕色盒子区域，避免盒子浅色高光被当成纸
    brown_mask = build_brown_box_mask(roi)
    mask[brown_mask > 0] = 0

    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    k9 = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k9, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k5, iterations=1)

    return mask


def build_a4_paper_edge(roi):
    mask = build_white_a4_mask(roi)

    # 只提取白纸边界带，不直接用整张白色连通域的外轮廓
    k_erode = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    inner = cv2.erode(mask, k_erode, iterations=1)
    border = cv2.subtract(mask, inner)

    edge_mask = cv2.Canny(border, 25, 95, apertureSize=3, L2gradient=True)

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    grad_edge = auto_canny(gray, 0.28)

    # 颜色边界和灰度梯度取交集附近，降低白色桌面外框干扰
    k_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    border_band = cv2.dilate(border, k_dilate, iterations=1)
    grad_edge[border_band == 0] = 0

    edge = cv2.bitwise_or(edge_mask, grad_edge)

    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edge = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, k3, iterations=1)

    return edge


def build_edges(gray, roi=None, prefer_a4=False):
    blur3 = cv2.GaussianBlur(gray, (3, 3), 0)
    blur5 = cv2.GaussianBlur(gray, (5, 5), 0)

    canny1 = auto_canny(blur3, 0.45)
    canny2 = auto_canny(blur5, 0.30)
    canny3 = cv2.Canny(blur5, 35, 120, apertureSize=3, L2gradient=True)

    sx = cv2.Scharr(blur5, cv2.CV_32F, 1, 0)
    sy = cv2.Scharr(blur5, cv2.CV_32F, 0, 1)

    mag = cv2.magnitude(sx, sy)
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    _, grad = cv2.threshold(mag, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    merged = cv2.bitwise_or(canny1, canny2)
    merged = cv2.bitwise_or(merged, canny3)
    merged = cv2.bitwise_or(merged, grad)

    if prefer_a4 and roi is not None:
        paper_edge = build_a4_paper_edge(roi)
        merged = cv2.bitwise_or(merged, paper_edge)

    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    k7 = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

    edge1 = cv2.morphologyEx(merged, cv2.MORPH_CLOSE, k5, iterations=1)
    edge1 = cv2.morphologyEx(edge1, cv2.MORPH_OPEN, k3, iterations=1)

    edge2 = cv2.morphologyEx(merged, cv2.MORPH_CLOSE, k7, iterations=2)
    edge2 = cv2.morphologyEx(edge2, cv2.MORPH_OPEN, k3, iterations=1)

    kh = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    kv = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 15))

    edge_h = cv2.morphologyEx(merged, cv2.MORPH_CLOSE, kh, iterations=1)
    edge_v = cv2.morphologyEx(merged, cv2.MORPH_CLOSE, kv, iterations=1)

    edge3 = cv2.bitwise_or(edge_h, edge_v)
    edge3 = cv2.morphologyEx(edge3, cv2.MORPH_CLOSE, k5, iterations=1)

    if prefer_a4 and roi is not None:
        paper_edge = build_a4_paper_edge(roi)
        return [paper_edge, merged, edge1, edge2, edge3]

    return [merged, edge1, edge2, edge3]


def side_edge_coverage(edge, p1, p2, radius=2):
    p1 = np.asarray(p1, dtype=np.float32)
    p2 = np.asarray(p2, dtype=np.float32)

    length = int(max(float(np.linalg.norm(p2 - p1)), 1.0))
    samples = max(30, min(length, 280))

    xs = np.linspace(p1[0], p2[0], samples)
    ys = np.linspace(p1[1], p2[1], samples)

    h, w = edge.shape[:2]
    hit = 0

    for x, y in zip(xs, ys):
        xi = int(round(float(x)))
        yi = int(round(float(y)))

        x1 = max(0, xi - radius)
        y1 = max(0, yi - radius)
        x2 = min(w, xi + radius + 1)
        y2 = min(h, yi + radius + 1)

        if bool(np.any(edge[y1:y2, x1:x2] > 0)):
            hit += 1

    return hit / float(samples)


def quad_edge_coverage(edge, quad):
    quad = order_quad_points(quad)
    values = []

    for i in range(4):
        value = side_edge_coverage(edge, quad[i], quad[(i + 1) % 4])
        values.append(value)

    return float(np.mean(values)), float(min(values))


def contour_candidates(edge, roi_w, roi_h, local_xyxy, prefer_a4=False):
    contours, _ = cv2.findContours(edge, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    roi_area = float(roi_w * roi_h)

    for cnt in contours:
        area = float(cv2.contourArea(cnt))

        if area < roi_area * 0.004:
            continue

        peri = cv2.arcLength(cnt, True)

        if peri < 70:
            continue

        for eps in [0.006, 0.010, 0.014, 0.020, 0.028, 0.040, 0.055]:
            approx = cv2.approxPolyDP(cnt, eps * peri, True)

            if len(approx) == 4:
                quad = approx.reshape(4, 2).astype(np.float32)
                quad = order_quad_points(quad)
                quad = clip_quad(quad, roi_w, roi_h)
                if prefer_a4:
                    quad = clamp_quad_to_yolo_band(quad, local_xyxy, roi_w, roi_h, 1.10)

                if is_valid_quad(quad, roi_w, roi_h, local_xyxy, prefer_a4):
                    cov_mean, cov_min = quad_edge_coverage(edge, quad)
                    candidates.append(
                        {
                            "quad": quad,
                            "source": "contour4",
                            "score": area * 0.12 + cov_mean * 5200 + cov_min * 4000,
                        }
                    )

        rect = cv2.minAreaRect(cnt)
        quad = cv2.boxPoints(rect).astype(np.float32)
        quad = order_quad_points(quad)
        quad = clip_quad(quad, roi_w, roi_h)
        if prefer_a4:
            quad = clamp_quad_to_yolo_band(quad, local_xyxy, roi_w, roi_h, 1.10)

        if is_valid_quad(quad, roi_w, roi_h, local_xyxy, prefer_a4):
            cov_mean, cov_min = quad_edge_coverage(edge, quad)
            candidates.append(
                {
                    "quad": quad,
                    "source": "minArea",
                    "score": area * 0.08 + cov_mean * 4300 + cov_min * 3300,
                }
            )

    return candidates


def line_intersection(l1, l2):
    x1, y1, x2, y2 = [float(v) for v in l1]
    x3, y3, x4, y4 = [float(v) for v in l2]

    a1 = y2 - y1
    b1 = x1 - x2
    c1 = a1 * x1 + b1 * y1

    a2 = y4 - y3
    b2 = x3 - x4
    c2 = a2 * x3 + b2 * y3

    det = a1 * b2 - a2 * b1

    if abs(det) < 1e-6:
        return None

    x = (b2 * c1 - b1 * c2) / det
    y = (a1 * c2 - a2 * c1) / det

    return [x, y]


def hough_candidates(edge, roi_w, roi_h, local_xyxy, prefer_a4=False):
    min_len = int(max(35, min(roi_w, roi_h) * 0.16))

    lines = cv2.HoughLinesP(
        edge,
        rho=1,
        theta=np.pi / 180,
        threshold=36,
        minLineLength=min_len,
        maxLineGap=28,
    )

    if lines is None:
        return []

    lines = lines.reshape(-1, 4)

    horizontal = []
    vertical = []

    for x1, y1, x2, y2 in lines:
        dx = x2 - x1
        dy = y2 - y1

        length = float(np.hypot(dx, dy))

        if length < min_len:
            continue

        angle = abs(float(np.degrees(np.arctan2(dy, dx))))

        if angle > 180:
            angle -= 180

        if angle < 35 or angle > 145:
            horizontal.append(((x1, y1, x2, y2), (y1 + y2) / 2.0, length))
        elif 55 < angle < 125:
            vertical.append(((x1, y1, x2, y2), (x1 + x2) / 2.0, length))

    if len(horizontal) < 2 or len(vertical) < 2:
        return []

    horizontal.sort(key=lambda x: x[1])
    vertical.sort(key=lambda x: x[1])

    top_pool = horizontal[: min(4, len(horizontal))]
    bottom_pool = horizontal[-min(4, len(horizontal)):]
    left_pool = vertical[: min(4, len(vertical))]
    right_pool = vertical[-min(4, len(vertical)):]

    candidates = []

    for top in top_pool:
        for bottom in bottom_pool:
            if bottom[1] <= top[1]:
                continue

            for left in left_pool:
                for right in right_pool:
                    if right[1] <= left[1]:
                        continue

                    pts = [
                        line_intersection(top[0], left[0]),
                        line_intersection(top[0], right[0]),
                        line_intersection(bottom[0], right[0]),
                        line_intersection(bottom[0], left[0]),
                    ]

                    if any(p is None for p in pts):
                        continue

                    quad = np.asarray(pts, dtype=np.float32)
                    quad = order_quad_points(quad)
                    quad = clip_quad(quad, roi_w, roi_h)
                    if prefer_a4:
                        quad = clamp_quad_to_yolo_band(quad, local_xyxy, roi_w, roi_h, 1.10)

                    if is_valid_quad(quad, roi_w, roi_h, local_xyxy, prefer_a4):
                        cov_mean, cov_min = quad_edge_coverage(edge, quad)
                        length_sum = top[2] + bottom[2] + left[2] + right[2]

                        candidates.append(
                            {
                                "quad": quad,
                                "source": "hough4",
                                "score": cov_mean * 5000
                                         + cov_min * 4000
                                         + length_sum * 2.0,
                            }
                        )

    return candidates


def yolo_candidates(local_xyxy, roi_w, roi_h, prefer_a4=False):
    x1, y1, x2, y2 = [float(v) for v in local_xyxy]

    if prefer_a4:
        scales = [-0.012, -0.006, 0.0, 0.006, 0.012]
    else:
        scales = [-0.040, -0.025, -0.010, 0.0, 0.015, 0.030]

    candidates = []

    for s in scales:
        dx = (x2 - x1) * s
        dy = (y2 - y1) * s

        quad = box_to_quad([x1 - dx, y1 - dy, x2 + dx, y2 + dy])
        quad = clip_quad(quad, roi_w, roi_h)
        if prefer_a4:
            quad = clamp_quad_to_yolo_band(quad, local_xyxy, roi_w, roi_h, 1.10)

        if is_valid_quad(quad, roi_w, roi_h, local_xyxy, prefer_a4):
            candidates.append(
                {
                    "quad": quad,
                    "source": "yolo",
                    "score": 900.0 if abs(s) < 1e-6 else 700.0,
                }
            )

    return candidates


def perspective_border_score(gray, quad):
    quad = order_quad_points(quad)

    long_side, short_side = calc_quad_size(quad)

    dst_w = int(np.clip(long_side, 90, 900))
    dst_h = int(np.clip(short_side, 70, 650))

    dst = np.array(
        [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    warped = cv2.warpPerspective(gray, matrix, (dst_w, dst_h))

    edge = auto_canny(cv2.GaussianBlur(warped, (3, 3), 0), 0.30)

    band = max(4, int(min(dst_w, dst_h) * 0.04))

    top = np.mean(edge[:band, :] > 0)
    bottom = np.mean(edge[-band:, :] > 0)
    left = np.mean(edge[:, :band] > 0)
    right = np.mean(edge[:, -band:] > 0)

    return float((top + bottom + left + right) / 4.0)


def score_candidate(cand, edge, gray, local_xyxy, prefer_a4=False):
    quad = cand["quad"]

    qb = bbox_from_quad(quad)
    yb = tuple(float(v) for v in local_xyxy)

    iou = bbox_iou(qb, yb)

    q_area = bbox_area(qb)
    y_area = max(bbox_area(yb), 1.0)
    area_ratio = q_area / y_area

    q_center = bbox_center(qb)
    y_center = bbox_center(yb)

    y_diag = max(
        float(
            np.linalg.norm(
                np.array([yb[2] - yb[0], yb[3] - yb[1]], dtype=np.float32)
            )
        ),
        1.0,
    )

    center_dist = float(np.linalg.norm(q_center - y_center) / y_diag)

    cov_mean, cov_min = quad_edge_coverage(edge, quad)
    cov_balance = cov_mean - cov_min
    persp = perspective_border_score(gray, quad)

    long_side, short_side = calc_quad_size(quad)
    aspect = long_side / (short_side + 1e-6)

    score = float(cand["score"])

    score += cov_mean * 9000.0
    score += cov_min * 9000.0
    score -= cov_balance * 12000.0
    score += persp * 6000.0
    score += iou * 6000.0
    score -= center_dist * 6000.0

    if prefer_a4:
        target = A4_LONG_MM / A4_SHORT_MM

        score -= abs(aspect - target) * 14000.0
        score -= abs(area_ratio - 0.96) * 9000.0

        if area_ratio > 1.02:
            score -= (area_ratio - 1.02) * 30000.0

        if area_ratio < 0.78:
            score -= (0.78 - area_ratio) * 18000.0
    else:
        if area_ratio > 1.06:
            score -= (area_ratio - 1.06) * 12000.0

        if area_ratio < 0.50:
            score -= (0.50 - area_ratio) * 6000.0

        if aspect > 5.5:
            score -= (aspect - 5.5) * 3000.0

    return float(score)


def deduplicate_candidates(candidates):
    kept = []

    candidates = sorted(candidates, key=lambda x: x["score"], reverse=True)

    for cand in candidates:
        box = bbox_from_quad(cand["quad"])

        duplicate = False

        for old in kept:
            old_box = bbox_from_quad(old["quad"])

            if bbox_iou(box, old_box) > 0.90:
                duplicate = True
                break

        if not duplicate:
            kept.append(cand)

        if len(kept) >= 40:
            break

    return kept


def mask_to_edge(mask):
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edge = cv2.Canny(mask, 35, 120, apertureSize=3, L2gradient=True)
    edge = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, k3, iterations=1)
    return edge


def mask_quad_candidates(mask, roi_w, roi_h, local_xyxy, prefer_a4=False):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    roi_area = float(roi_w * roi_h)

    for cnt in contours:
        area = float(cv2.contourArea(cnt))

        if prefer_a4:
            min_area = roi_area * 0.035
        else:
            min_area = roi_area * 0.020

        if area < min_area:
            continue

        peri = cv2.arcLength(cnt, True)

        if peri < 80:
            continue

        for eps in [0.006, 0.010, 0.014, 0.020, 0.028, 0.040, 0.055]:
            approx = cv2.approxPolyDP(cnt, eps * peri, True)

            if len(approx) == 4:
                quad = approx.reshape(4, 2).astype(np.float32)
                quad = order_quad_points(quad)
                quad = clip_quad(quad, roi_w, roi_h)
                if prefer_a4:
                    quad = clamp_quad_to_yolo_band(quad, local_xyxy, roi_w, roi_h, 1.10)

                if is_valid_quad(quad, roi_w, roi_h, local_xyxy, prefer_a4):
                    candidates.append(
                        {
                            "quad": quad,
                            "source": "color_mask_quad",
                            "score": area * 0.22,
                        }
                    )

        rect = cv2.minAreaRect(cnt)
        quad = cv2.boxPoints(rect).astype(np.float32)
        quad = order_quad_points(quad)
        quad = clip_quad(quad, roi_w, roi_h)
        if prefer_a4:
            quad = clamp_quad_to_yolo_band(quad, local_xyxy, roi_w, roi_h, 1.10)

        if is_valid_quad(quad, roi_w, roi_h, local_xyxy, prefer_a4):
            candidates.append(
                {
                    "quad": quad,
                    "source": "color_mask_minArea",
                    "score": area * 0.18,
                }
            )

    return candidates


def color_separated_candidates(roi, roi_w, roi_h, local_xyxy, prefer_a4=False):
    if prefer_a4:
        mask = build_white_a4_mask(roi)
        edge = mask_to_edge(mask)
        source_prefix = "white_a4"
    else:
        mask = build_brown_box_mask(roi)
        edge = mask_to_edge(mask)
        source_prefix = "brown_box"

    candidates = mask_quad_candidates(mask, roi_w, roi_h, local_xyxy, prefer_a4)

    candidates += contour_candidates(edge, roi_w, roi_h, local_xyxy, prefer_a4)
    candidates += hough_candidates(edge, roi_w, roi_h, local_xyxy, prefer_a4)

    for cand in candidates:
        cand["source"] = f'{source_prefix}_{cand["source"]}'
        cand["score"] = float(cand["score"]) + 3500.0

    return candidates, mask, edge


def color_mask_fill_ratio(mask, quad):
    h, w = mask.shape[:2]
    quad = clip_quad(quad, w, h).astype(np.int32)

    poly = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(poly, [quad], 255)

    poly_area = float(np.count_nonzero(poly))

    if poly_area <= 1:
        return 0.0

    hit = float(np.count_nonzero(cv2.bitwise_and(mask, poly)))
    return hit / poly_area


def score_color_candidate(cand, edge, gray, local_xyxy, color_mask, prefer_a4=False):
    base_score = score_candidate(cand, edge, gray, local_xyxy, prefer_a4)

    quad = cand["quad"]
    fill_ratio = color_mask_fill_ratio(color_mask, quad)

    if prefer_a4:
        color_score = fill_ratio * 8000.0
        if fill_ratio < 0.34:
            color_score -= (0.34 - fill_ratio) * 18000.0
    else:
        color_score = fill_ratio * 16000.0
        if fill_ratio < 0.32:
            color_score -= (0.32 - fill_ratio) * 28000.0

    return float(base_score + color_score)


def refine_rotated_rect(frame, xyxy, prefer_a4=False):
    x1, y1, x2, y2 = [int(v) for v in xyxy]

    image_h, image_w = frame.shape[:2]

    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    pad = int(max(12, max(bw, bh) * (0.035 if prefer_a4 else 0.055)))

    rx1 = max(0, x1 - pad)
    ry1 = max(0, y1 - pad)
    rx2 = min(image_w, x2 + pad)
    ry2 = min(image_h, y2 + pad)

    roi = frame[ry1:ry2, rx1:rx2]

    if roi.size == 0:
        quad = box_to_quad([x1, y1, x2, y2])
        long_side, short_side = calc_quad_size(quad)
        return {
            "w": long_side,
            "h": short_side,
            "quad": quad.astype(np.int32),
            "source": "fallback_empty_roi",
        }

    roi_h, roi_w = roi.shape[:2]

    local_xyxy = [x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    edge = cv2.Canny(gray, 50, 130, L2gradient=True)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edge = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(edge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        quad = box_to_quad([x1, y1, x2, y2])
        long_side, short_side = calc_quad_size(quad)
        return {
            "w": long_side,
            "h": short_side,
            "quad": quad.astype(np.int32),
            "source": "fallback_no_contour",
        }

    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:3]

    best_quad = None
    best_score = -1e18

    for cnt in contours:
        area = float(cv2.contourArea(cnt))

        if area < roi_w * roi_h * 0.05:
            continue

        rect = cv2.minAreaRect(cnt)
        quad = cv2.boxPoints(rect).astype(np.float32)

        quad = order_quad_points(quad)
        quad = clip_quad(quad, roi_w, roi_h)

        if not is_valid_quad(quad, roi_w, roi_h, local_xyxy, prefer_a4):
            continue

        cov_mean, cov_min = quad_edge_coverage(edge, quad)

        long_side, short_side = calc_quad_size(quad)
        aspect = long_side / (short_side + 1e-6)

        score = area
        score += cov_mean * 3500
        score += cov_min * 3500

        if prefer_a4:
            target = A4_LONG_MM / A4_SHORT_MM
            score -= abs(aspect - target) * 5000

        if score > best_score:
            best_score = score
            best_quad = quad

    if best_quad is None:
        quad = box_to_quad([x1, y1, x2, y2])
        source = "fallback_no_candidate"
    else:
        quad = best_quad
        source = "fast_minArea"

    quad[:, 0] += rx1
    quad[:, 1] += ry1

    quad = clip_quad(quad, image_w, image_h)

    long_side, short_side = calc_quad_size(quad)

    return {
        "w": long_side,
        "h": short_side,
        "quad": quad.astype(np.int32),
        "source": source,
    }


def scan_document_like(frame, xyxy, prefer_a4=False):
    x1, y1, x2, y2 = [int(v) for v in xyxy]

    H, W = frame.shape[:2]

    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    pad = int(max(6, max(bw, bh) * (0.018 if prefer_a4 else 0.08)))

    rx1 = max(0, x1 - pad)
    ry1 = max(0, y1 - pad)
    rx2 = min(W, x2 + pad)
    ry2 = min(H, y2 + pad)

    roi = frame[ry1:ry2, rx1:rx2]

    if roi.size == 0:
        quad = box_to_quad([x1, y1, x2, y2])
        long, short = calc_quad_size(quad)
        return {
            "quad": quad.astype(np.int32),
            "w": long,
            "h": short,
            "source": "fallback_empty_roi",
        }

    roi_h, roi_w = roi.shape[:2]

    local_xyxy = [x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1]

    gray = preprocess_roi(roi)

    color_candidates, color_mask, color_edge = color_separated_candidates(
        roi,
        roi_w,
        roi_h,
        local_xyxy,
        prefer_a4,
    )

    edges_list = build_edges(gray, roi, prefer_a4)

    candidates = []

    candidates += color_candidates

    for edge in edges_list:
        candidates += contour_candidates(edge, roi_w, roi_h, local_xyxy, prefer_a4)

    for edge in edges_list:
        candidates += hough_candidates(edge, roi_w, roi_h, local_xyxy, prefer_a4)

    candidates += yolo_candidates(local_xyxy, roi_w, roi_h, prefer_a4)

    if not candidates:
        quad = box_to_quad([x1, y1, x2, y2])
        long, short = calc_quad_size(quad)
        return {
            "quad": quad.astype(np.int32),
            "w": long,
            "h": short,
            "source": "fallback_no_candidate",
        }

    candidates = deduplicate_candidates(candidates)

    best = None
    best_score = -1e18

    all_edges = [color_edge] + edges_list

    for cand in candidates:
        for edge in all_edges:
            score = score_color_candidate(
                cand,
                edge,
                gray,
                local_xyxy,
                color_mask,
                prefer_a4,
            )

            if "white_a4" in cand["source"] or "brown_box" in cand["source"]:
                score += 5000.0

            if score > best_score:
                best_score = score
                best = cand

    if best is None:
        quad = box_to_quad([x1, y1, x2, y2])
        source = "fallback_no_best"
    else:
        quad = best["quad"].copy()
        source = best["source"]

    quad[:, 0] += rx1
    quad[:, 1] += ry1

    quad = clip_quad(quad, W, H)

    long, short = calc_quad_size(quad)

    return {
        "quad": quad.astype(np.int32),
        "w": long,
        "h": short,
        "source": source,
    }


def quad_inside_ratio(inner_quad, outer_quad):
    ib = bbox_from_quad(inner_quad)
    ob = bbox_from_quad(outer_quad)

    ix1 = max(ib[0], ob[0])
    iy1 = max(ib[1], ob[1])
    ix2 = min(ib[2], ob[2])
    iy2 = min(ib[3], ob[3])

    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(bbox_area(ib), 1.0)

    return float(inter / area)


def quad_similarity(q1, q2):
    b1 = bbox_from_quad(q1)
    b2 = bbox_from_quad(q2)

    iou = bbox_iou(b1, b2)

    c1 = bbox_center(b1)
    c2 = bbox_center(b2)

    diag = max(
        np.linalg.norm(
            np.array(
                [
                    max(b1[2], b2[2]) - min(b1[0], b2[0]),
                    max(b1[3], b2[3]) - min(b1[1], b2[1]),
                ],
                dtype=np.float32,
            )
        ),
        1.0,
    )

    center_dist = float(np.linalg.norm(c1 - c2) / diag)

    return iou, center_dist


def largest_contiguous_segment(flags, prefer_center=None, min_len=8):
    flags = np.asarray(flags, dtype=np.uint8).reshape(-1)
    best = None
    start = None

    for i, v in enumerate(flags):
        if v and start is None:
            start = i

        if (not v or i == len(flags) - 1) and start is not None:
            end = i - 1 if not v else i
            length = end - start + 1

            if length >= min_len:
                if prefer_center is None:
                    score = float(length)
                else:
                    center = (start + end) / 2.0
                    score = float(length) - abs(center - float(prefer_center)) * 0.15

                if best is None or score > best[0]:
                    best = (score, start, end)

            start = None

    if best is None:
        return None

    return int(best[1]), int(best[2])


def smooth_1d(values, k=17):
    values = np.asarray(values, dtype=np.float32)

    if values.size == 0:
        return values

    k = int(max(3, k))
    if k % 2 == 0:
        k += 1

    kernel = np.ones(k, dtype=np.float32) / float(k)
    return np.convolve(values, kernel, mode="same")


def estimate_white_page_bbox_from_mask(mask, box_local_xyxy):
    h, w = mask.shape[:2]

    bx1, by1, bx2, by2 = [int(round(float(v))) for v in box_local_xyxy]

    margin = max(6, int(min(w, h) * 0.018))

    ex1 = max(0, bx1 - margin)
    ey1 = max(0, by1 - margin)
    ex2 = min(w - 1, bx2 + margin)
    ey2 = min(h - 1, by2 + margin)

    usable = np.ones((h, w), dtype=np.uint8)
    usable[ey1:ey2 + 1, ex1:ex2 + 1] = 0

    # 用盒子四周可见的白纸区域估计纸张边界：
    # 左右边界主要看 box 上下两侧 + 左右露出的纸；
    # 上下边界主要看 box 左右两侧 + 上下露出的纸。
    valid_mask = cv2.bitwise_and(mask, mask, mask=usable)

    col_den = np.zeros(w, dtype=np.float32)
    row_den = np.zeros(h, dtype=np.float32)

    for x in range(w):
        valid_col = usable[:, x] > 0
        count = int(np.count_nonzero(valid_col))
        if count > 0:
            col_den[x] = float(np.count_nonzero(valid_mask[:, x])) / float(count)

    for y in range(h):
        valid_row = usable[y, :] > 0
        count = int(np.count_nonzero(valid_row))
        if count > 0:
            row_den[y] = float(np.count_nonzero(valid_mask[y, :])) / float(count)

    col_den = smooth_1d(col_den, 15)
    row_den = smooth_1d(row_den, 15)

    # 自适应阈值：白纸区域列/行密度通常明显高于背景
    c_thr = max(0.08, min(0.35, float(np.percentile(col_den, 80)) * 0.46))
    r_thr = max(0.08, min(0.35, float(np.percentile(row_den, 80)) * 0.46))

    col_flags = col_den > c_thr
    row_flags = row_den > r_thr

    center_x = (bx1 + bx2) / 2.0
    center_y = (by1 + by2) / 2.0

    x_seg = largest_contiguous_segment(col_flags, center_x, min_len=max(8, int(w * 0.16)))
    y_seg = largest_contiguous_segment(row_flags, center_y, min_len=max(8, int(h * 0.16)))

    if x_seg is None or y_seg is None:
        return None

    x1, x2 = x_seg
    y1, y2 = y_seg

    if x2 <= x1 or y2 <= y1:
        return None

    return [float(x1), float(y1), float(x2), float(y2)]


def bbox_to_axis_quad(b):
    x1, y1, x2, y2 = [float(v) for v in b]
    return np.array(
        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        dtype=np.float32,
    )


def refine_a4_by_visible_white_margins(frame, a4, box, a4_xyxy):
    """
    v5 强制贴边版：
    这个版本不再主要相信普通 Canny / minArea 的大轮廓。
    它只在 YOLO 的 A4 框附近找“真实白纸区域”，再把盒子遮挡处临时补回纸面，
    最后用重建后的纸面外接四边形替换 A4 框。

    解决的问题：
    - 白色桌面 / 浅色背景把 A4 框吸大；
    - 普通边缘检测优先选到更大的背景边缘；
    - 盒子遮挡 A4 中间，导致白纸区域断裂。
    """
    if a4 is None or box is None:
        return a4

    H, W = frame.shape[:2]

    ax1, ay1, ax2, ay2 = [int(v) for v in a4_xyxy]
    aw = max(1, ax2 - ax1)
    ah = max(1, ay2 - ay1)

    # 关键：A4 搜索范围只允许比 YOLO A4 框略大一点，禁止跑到桌面远处。
    pad = int(max(5, max(aw, ah) * 0.012))

    rx1 = max(0, ax1 - pad)
    ry1 = max(0, ay1 - pad)
    rx2 = min(W, ax2 + pad)
    ry2 = min(H, ay2 + pad)

    roi = frame[ry1:ry2, rx1:rx2]

    if roi.size == 0:
        return a4

    roi_h, roi_w = roi.shape[:2]

    box_quad_local = np.asarray(box["quad"], dtype=np.float32).copy()
    box_quad_local[:, 0] -= rx1
    box_quad_local[:, 1] -= ry1
    box_quad_local = clip_quad(box_quad_local, roi_w, roi_h)

    box_local_bbox = bbox_from_quad(box_quad_local)

    if bbox_area(box_local_bbox) <= 10:
        return a4

    # 用更严格的白纸 mask，而不是整图边缘。
    white_mask = build_tight_white_a4_mask(roi)

    # 桌面如果也是白的，最大连通域会失败。
    # 这里不取最大连通域，而是只保留盒子四周附近的白纸支撑区域。
    support = collect_white_support_around_box(white_mask, box_local_bbox)

    if support is None or np.count_nonzero(support) < roi_w * roi_h * 0.03:
        support = white_mask.copy()

    # 盒子遮挡导致 A4 断裂：把盒子区域临时补白，重建完整纸面。
    box_fill = np.zeros_like(support)
    cv2.fillPoly(box_fill, [box_quad_local.astype(np.int32)], 255)

    # 盒子区域稍微膨胀，确保白纸碎片能连起来。
    k_box = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    box_fill = cv2.dilate(box_fill, k_box, iterations=1)

    reconstructed = cv2.bitwise_or(support, box_fill)

    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    k7 = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))

    reconstructed = cv2.morphologyEx(reconstructed, cv2.MORPH_CLOSE, k7, iterations=2)
    reconstructed = cv2.morphologyEx(reconstructed, cv2.MORPH_OPEN, k3, iterations=1)

    candidates = a4_reconstruct_candidates(
        reconstructed,
        white_mask,
        box_quad_local,
        roi_w,
        roi_h,
    )

    if not candidates:
        # 最后兜底：用白纸投影估计一个紧框。
        bbox = estimate_white_page_bbox_from_mask(white_mask, box_local_bbox)
        if bbox is not None:
            candidates.append(
                {
                    "quad": bbox_to_axis_quad(bbox),
                    "source": "tight_projection",
                    "score": 1000.0,
                }
            )

    if not candidates:
        return a4

    old_quad = np.asarray(a4["quad"], dtype=np.float32)
    old_bbox = bbox_from_quad(old_quad)
    old_area = max(bbox_area(old_bbox), 1.0)

    box_global_bbox = bbox_from_quad(box["quad"])
    target = A4_LONG_MM / A4_SHORT_MM

    best_quad = None
    best_score = -1e18
    best_source = "a4_tight_v5"

    for cand in candidates:
        q = order_quad_points(cand["quad"])
        q = clip_quad(q, roi_w, roi_h)

        q_global = q.copy()
        q_global[:, 0] += rx1
        q_global[:, 1] += ry1
        q_global = clip_quad(q_global, W, H)

        q_bbox = bbox_from_quad(q_global)
        q_area = max(bbox_area(q_bbox), 1.0)

        contain_box = bbox_inside_ratio(box_global_bbox, q_bbox)

        if contain_box < 0.86:
            continue

        long_side, short_side = calc_quad_size(q_global)
        aspect = long_side / (short_side + 1e-6)

        if abs(aspect - target) > 0.42:
            continue

        area_to_old = q_area / old_area

        # 不允许比旧框更大太多；否则又是在吸背景。
        if area_to_old > 1.03:
            continue

        # 不能缩到只剩盒子。
        box_area = max(bbox_area(box_global_bbox), 1.0)
        paper_to_box = q_area / box_area

        if paper_to_box < 1.12:
            continue

        fill_ratio = color_mask_fill_ratio(white_mask, q)

        # 贴边评分：更偏向“小而合理”的 A4，而不是大背景框。
        shrink_gain = max(0.0, 1.0 - area_to_old)

        score = float(cand.get("score", 0.0))
        score += contain_box * 16000.0
        score += fill_ratio * 11000.0
        score += shrink_gain * 24000.0
        score -= abs(aspect - target) * 18000.0
        score -= max(0.0, area_to_old - 1.0) * 50000.0

        if score > best_score:
            best_score = score
            best_quad = q_global
            best_source = cand.get("source", "a4_tight_v5")

    if best_quad is None:
        return a4

    # 四边微调：只允许向内贴强边缘，不能向外扩。
    best_quad = tighten_quad_to_local_edges(frame, best_quad, box["quad"])

    # 微调后再次安全检查。
    if bbox_inside_ratio(box_global_bbox, bbox_from_quad(best_quad)) < 0.86:
        return a4

    long_side, short_side = calc_quad_size(best_quad)

    result = dict(a4)
    result["quad"] = best_quad.astype(np.int32)
    result["w"] = float(long_side)
    result["h"] = float(short_side)
    result["source"] = str(best_source)

    return result


def build_tight_white_a4_mask(roi):
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)

    # 比 build_white_a4_mask 更严格：只抓低饱和、高亮、Lab 接近中性的白纸。
    mask_hsv_a = cv2.inRange(hsv, (0, 0, 145), (180, 75, 255))
    mask_hsv_b = cv2.inRange(hsv, (0, 0, 165), (180, 105, 255))

    mask_lab_a = cv2.inRange(lab, (135, 110, 108), (255, 148, 150))
    mask_lab_b = cv2.inRange(lab, (155, 112, 110), (255, 146, 148))

    mask = cv2.bitwise_or(
        cv2.bitwise_and(mask_hsv_a, mask_lab_a),
        cv2.bitwise_and(mask_hsv_b, mask_lab_b),
    )

    brown_mask = build_brown_box_mask(roi)
    mask[brown_mask > 0] = 0

    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5, iterations=1)

    return mask


def collect_white_support_around_box(mask, box_bbox):
    h, w = mask.shape[:2]
    bx1, by1, bx2, by2 = [int(round(float(v))) for v in box_bbox]

    bx1 = max(0, min(w - 1, bx1))
    bx2 = max(0, min(w - 1, bx2))
    by1 = max(0, min(h - 1, by1))
    by2 = max(0, min(h - 1, by2))

    if bx2 <= bx1 or by2 <= by1:
        return None

    band = int(max(12, min(w, h) * 0.055))

    support = np.zeros_like(mask)

    # 只采集盒子四周能看见的白纸，不采集远处背景。
    left_x1 = max(0, bx1 - band * 4)
    left_x2 = min(w, bx1 + band)
    right_x1 = max(0, bx2 - band)
    right_x2 = min(w, bx2 + band * 4)

    top_y1 = max(0, by1 - band * 4)
    top_y2 = min(h, by1 + band)
    bottom_y1 = max(0, by2 - band)
    bottom_y2 = min(h, by2 + band * 4)

    support[:, left_x1:left_x2] = mask[:, left_x1:left_x2]
    support[:, right_x1:right_x2] = mask[:, right_x1:right_x2]
    support[top_y1:top_y2, :] = mask[top_y1:top_y2, :]
    support[bottom_y1:bottom_y2, :] = mask[bottom_y1:bottom_y2, :]

    # 同时保留 YOLO A4 框内的白纸主体，但去掉离盒子太远的孤立白块。
    dil = np.zeros_like(mask)
    cv2.rectangle(
        dil,
        (max(0, bx1 - band * 5), max(0, by1 - band * 5)),
        (min(w - 1, bx2 + band * 5), min(h - 1, by2 + band * 5)),
        255,
        -1,
    )

    support = cv2.bitwise_or(support, cv2.bitwise_and(mask, dil))

    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    support = cv2.morphologyEx(support, cv2.MORPH_CLOSE, k5, iterations=1)

    return support


def a4_reconstruct_candidates(reconstructed, white_mask, box_quad_local, roi_w, roi_h):
    contours, _ = cv2.findContours(
        reconstructed,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    candidates = []

    if not contours:
        return candidates

    box_bbox = bbox_from_quad(box_quad_local)
    target = A4_LONG_MM / A4_SHORT_MM

    for cnt in contours:
        area = float(cv2.contourArea(cnt))

        if area < roi_w * roi_h * 0.035:
            continue

        cand_list = []

        rect = cv2.minAreaRect(cnt)
        rect_quad = cv2.boxPoints(rect).astype(np.float32)
        rect_quad = order_quad_points(rect_quad)
        rect_quad = clip_quad(rect_quad, roi_w, roi_h)
        cand_list.append(("tight_minArea_reconstruct", rect_quad, area))

        peri = cv2.arcLength(cnt, True)

        for eps in [0.004, 0.006, 0.009, 0.012, 0.016, 0.022, 0.030]:
            approx = cv2.approxPolyDP(cnt, eps * peri, True)

            if len(approx) == 4:
                q = approx.reshape(4, 2).astype(np.float32)
                q = order_quad_points(q)
                q = clip_quad(q, roi_w, roi_h)
                cand_list.append(("tight_approx4_reconstruct", q, area))

        for source, q, base_area in cand_list:
            qb = bbox_from_quad(q)

            if bbox_inside_ratio(box_bbox, qb) < 0.84:
                continue

            long_side, short_side = calc_quad_size(q)
            aspect = long_side / (short_side + 1e-6)

            if abs(aspect - target) > 0.44:
                continue

            fill_ratio = color_mask_fill_ratio(white_mask, q)
            box_area = max(bbox_area(box_bbox), 1.0)
            q_area = max(bbox_area(qb), 1.0)
            paper_to_box = q_area / box_area

            if paper_to_box < 1.08:
                continue

            score = 0.0
            score += base_area * 0.08
            score += fill_ratio * 9000.0
            score -= abs(aspect - target) * 10000.0
            score += min(paper_to_box, 3.0) * 900.0

            candidates.append(
                {
                    "quad": q,
                    "source": source,
                    "score": float(score),
                }
            )

    candidates = sorted(candidates, key=lambda x: x["score"], reverse=True)
    return candidates[:12]


def tighten_quad_to_local_edges(frame, quad, box_quad):
    """
    A4 四边局部强边缘贴合：
    - 只在当前 A4 候选框内部小范围找强边；
    - 只允许向内收紧，不允许向外扩；
    - 避开盒子遮挡区域；
    - 收紧后必须仍然包含盒子。
    """
    H, W = frame.shape[:2]

    quad = order_quad_points(np.asarray(quad, dtype=np.float32))
    box_bbox = bbox_from_quad(box_quad)

    x1, y1, x2, y2 = bbox_from_quad(quad)

    x1 = int(max(0, round(x1)))
    y1 = int(max(0, round(y1)))
    x2 = int(min(W - 1, round(x2)))
    y2 = int(min(H - 1, round(y2)))

    if x2 <= x1 or y2 <= y1:
        return quad

    roi = frame[y1:y2 + 1, x1:x2 + 1]

    if roi.size == 0:
        return quad

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    edge_gray = auto_canny(gray, 0.28)
    mask = build_tight_white_a4_mask(roi)
    edge_mask = mask_to_edge(mask)
    edge = cv2.bitwise_or(edge_gray, edge_mask)

    h, w = edge.shape[:2]

    bx1, by1, bx2, by2 = box_bbox
    bx1 -= x1
    bx2 -= x1
    by1 -= y1
    by2 -= y1

    margin_x = max(6, int(w * 0.10))
    margin_y = max(6, int(h * 0.10))

    def strongest_vertical(x_start, x_end):
        x_start = int(max(0, min(w - 1, x_start)))
        x_end = int(max(0, min(w - 1, x_end)))

        if x_end < x_start:
            x_start, x_end = x_end, x_start

        best_score = -1.0
        best_x = None

        yy1 = int(max(0, by1 - 4))
        yy2 = int(min(h - 1, by2 + 4))

        usable = np.ones(h, dtype=np.uint8)
        usable[yy1:yy2 + 1] = 0

        for x in range(x_start, x_end + 1):
            col = edge[:, x] > 0
            score = float(np.count_nonzero(col & (usable > 0)))

            if score > best_score:
                best_score = score
                best_x = x

        if best_score < max(5, h * 0.035):
            return None

        return best_x

    def strongest_horizontal(y_start, y_end):
        y_start = int(max(0, min(h - 1, y_start)))
        y_end = int(max(0, min(h - 1, y_end)))

        if y_end < y_start:
            y_start, y_end = y_end, y_start

        best_score = -1.0
        best_y = None

        xx1 = int(max(0, bx1 - 4))
        xx2 = int(min(w - 1, bx2 + 4))

        usable = np.ones(w, dtype=np.uint8)
        usable[xx1:xx2 + 1] = 0

        for y in range(y_start, y_end + 1):
            row = edge[y, :] > 0
            score = float(np.count_nonzero(row & (usable > 0)))

            if score > best_score:
                best_score = score
                best_y = y

        if best_score < max(5, w * 0.035):
            return None

        return best_y

    left_x = strongest_vertical(0, margin_x)
    right_x = strongest_vertical(w - 1 - margin_x, w - 1)
    top_y = strongest_horizontal(0, margin_y)
    bottom_y = strongest_horizontal(h - 1 - margin_y, h - 1)

    nx1 = float(x1)
    ny1 = float(y1)
    nx2 = float(x2)
    ny2 = float(y2)

    if left_x is not None:
        nx1 = float(x1 + left_x)

    if right_x is not None:
        nx2 = float(x1 + right_x)

    if top_y is not None:
        ny1 = float(y1 + top_y)

    if bottom_y is not None:
        ny2 = float(y1 + bottom_y)

    gbx1, gby1, gbx2, gby2 = box_bbox
    pad = 4.0

    if nx1 > gbx1 - pad:
        nx1 = float(x1)

    if nx2 < gbx2 + pad:
        nx2 = float(x2)

    if ny1 > gby1 - pad:
        ny1 = float(y1)

    if ny2 < gby2 + pad:
        ny2 = float(y2)

    refined = np.array(
        [[nx1, ny1], [nx2, ny1], [nx2, ny2], [nx1, ny2]],
        dtype=np.float32,
    )

    long_side, short_side = calc_quad_size(refined)
    aspect = long_side / (short_side + 1e-6)
    target = A4_LONG_MM / A4_SHORT_MM

    if abs(aspect - target) > 0.42:
        return quad

    if bbox_inside_ratio(box_bbox, bbox_from_quad(refined)) < 0.86:
        return quad

    return clip_quad(refined, W, H)


def ensure_one_color_per_box(a4, box):
    a4_quad = np.asarray(a4["quad"], dtype=np.float32)
    box_quad = np.asarray(box["quad"], dtype=np.float32)

    iou, center_dist = quad_similarity(a4_quad, box_quad)

    a4_area = max(quad_area(a4_quad), 1.0)
    box_area = max(quad_area(box_quad), 1.0)

    area_ratio = box_area / a4_area

    same_box = iou > 0.72 and center_dist < 0.12
    box_like_a4 = area_ratio > 0.82

    if same_box or box_like_a4:
        return {
            "draw_a4": True,
            "draw_box": False,
            "reason": "box 与 A4 框冲突，已执行颜色互斥，只保留 A4 黄色框",
            "iou": round(float(iou), 4),
            "center_dist": round(float(center_dist), 4),
            "area_ratio": round(float(area_ratio), 4),
        }

    return {
        "draw_a4": True,
        "draw_box": True,
        "reason": "A4 与 box 框不冲突",
        "iou": round(float(iou), 4),
        "center_dist": round(float(center_dist), 4),
        "area_ratio": round(float(area_ratio), 4),
    }


def draw_detection_result(display, a4, box, color_policy=None):
    overlay = display.copy()

    a4_quad = np.asarray(a4["quad"], dtype=np.int32)
    box_quad = np.asarray(box["quad"], dtype=np.int32)

    if color_policy is None:
        color_policy = {"draw_a4": True, "draw_box": True}

    draw_a4 = bool(color_policy.get("draw_a4", True))
    draw_box = bool(color_policy.get("draw_box", True))

    if draw_a4:
        cv2.polylines(overlay, [a4_quad], True, (0, 220, 255), 8, cv2.LINE_AA)
        cv2.polylines(display, [a4_quad], True, (0, 220, 255), 3, cv2.LINE_AA)

    if draw_box:
        cv2.polylines(overlay, [box_quad], True, (255, 95, 0), 9, cv2.LINE_AA)
        cv2.polylines(display, [box_quad], True, (255, 95, 0), 3, cv2.LINE_AA)

    display = cv2.addWeighted(overlay, 0.25, display, 0.75, 0)

    if draw_a4:
        for p in a4_quad:
            cv2.circle(display, tuple(int(v) for v in p), 5, (0, 220, 255), -1, cv2.LINE_AA)

    if draw_box:
        for p in box_quad:
            cv2.circle(display, tuple(int(v) for v in p), 5, (255, 95, 0), -1, cv2.LINE_AA)

    return display


def fail(msg, frame):
    return {
        "ok": False,
        "message": msg,
        "image": bgr_to_pil(frame),
    }


def measure_image(input_image, detector):
    frame = pil_to_bgr(input_image)
    display = frame.copy()

    dets = detector.detect(frame)

    if not dets:
        return fail("未检测到目标", display)

    a4_best = detector.choose_best_a4(dets, frame.shape)

    if a4_best is None:
        return fail("未检测到可靠A4：请确认A4纸完整入镜，或检查模型类别", display)

    box_best = detector.choose_best_box(dets, a4_best)

    if box_best is None:
        return fail("未检测到可靠盒子：请确认盒子在A4纸上且类别为box", display)

    if box_best["area"] > a4_best["area"] * 0.98:
        return fail("检测异常：盒子疑似被识别成A4，请重新拍摄或检查模型标注", display)

    a4 = scan_document_like(frame, a4_best["xyxy"], prefer_a4=True)

    if a4 is None:
        return fail("A4边缘检测失败", display)

    box = scan_document_like(frame, box_best["xyxy"], prefer_a4=False)

    if box is None:
        return fail("盒子边缘检测失败", display)

    # A4 二次优化：用盒子四周可见白纸边带重新收紧 A4 外框，防止吸到白色桌面/背景
    a4 = refine_a4_by_visible_white_margins(frame, a4, box, a4_best["xyxy"])

    inside_ratio = quad_inside_ratio(box["quad"], a4["quad"])

    if inside_ratio < 0.35:
        return fail("盒子边缘跑偏：检测结果与A4位置不一致，请重新拍摄", display)

    a4_long = max(float(a4["w"]), float(a4["h"]))
    a4_short = min(float(a4["w"]), float(a4["h"]))

    if a4_long <= 0 or a4_short <= 0:
        return fail("A4尺寸异常", display)

    scale_long = A4_LONG_MM / a4_long
    scale_short = A4_SHORT_MM / a4_short
    scale = (scale_long + scale_short) / 2.0

    box_long_mm = max(float(box["w"]), float(box["h"])) * scale
    box_short_mm = min(float(box["w"]), float(box["h"])) * scale

    features = {
        "ratio_long": box_long_mm / A4_LONG_MM,
        "ratio_short": box_short_mm / A4_SHORT_MM,
        "box_area_pix": float(box_best["area"]),
    }

    pred_height, refs = predict_height_from_samples(features)

    slot = "未知"

    if pred_height is not None:
        slot = classify_slot(box_long_mm, box_short_mm, pred_height)

    color_policy = ensure_one_color_per_box(a4, box)

    display = draw_detection_result(display, a4, box, color_policy)

    lines = [
        f"L: {mm_to_cm(box_long_mm)} cm",
        f"W: {mm_to_cm(box_short_mm)} cm",
    ]

    if pred_height is not None:
        lines.append(f"H: {mm_to_cm(pred_height)} cm")
    else:
        lines.append("H: 样本不足")

    lines.append(f"Slot: {slot}")
    lines.append(f"A4: {a4['source']}")
    lines.append(f"Box: {box['source']}")

    display = draw_text_panel(display, lines)

    return {
        "ok": True,
        "message": "测量完成：已使用 A4白纸重建 + 强制贴边收紧 + 局部边缘微调",
        "image": bgr_to_pil(display),
        "box_long_mm": round(float(box_long_mm), 1),
        "box_short_mm": round(float(box_short_mm), 1),
        "pred_height_mm": pred_height,
        "slot": slot,
        "features": features,
        "debug": {
            "a4_source": a4["source"],
            "box_source": box["source"],
            "height_refs": refs,
            "scale": round(float(scale), 6),
            "box_inside_a4_ratio": round(float(inside_ratio), 4),
            "a4_yolo": a4_best,
            "box_yolo": box_best,
            "color_policy": color_policy,
        },
    }