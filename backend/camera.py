import base64
import threading
import time
from io import BytesIO

import cv2
from PIL import Image

from measurement import measure_image
from tracking import recognize_tracking_number


class CameraManager:
    def __init__(self):
        self.cap = None
        self.running = False
        self.thread = None
        self.latest_image = None
        self.latest_result = None
        self.latest_tracking = None
        self.camera_source = 0

    def image_to_base64(self, image: Image.Image):
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=88)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def start(self, detector, camera_source=0):
        if self.running:
            return True, "摄像头已经启动"

        self.camera_source = camera_source
        self.latest_image = None
        self.latest_result = None
        self.latest_tracking = None

        self.cap = cv2.VideoCapture(camera_source, cv2.CAP_DSHOW)

        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(camera_source)

        if not self.cap.isOpened():
            self.cap = None
            return False, f"无法打开摄像头：{camera_source}"

        # 尽量提高外接摄像头清晰度，失败也不影响运行
        try:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
        except Exception:
            pass

        self.running = True
        self.thread = threading.Thread(
            target=self._loop,
            args=(detector,),
            daemon=True,
        )
        self.thread.start()

        return True, f"摄像头已启动：{camera_source}"

    def stop(self):
        self.running = False

        if self.thread is not None:
            self.thread.join(timeout=1.0)
            self.thread = None

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        return True, "摄像头已关闭"

    def _loop(self, detector):
        last_measure_time = 0
        last_ocr_time = 0
        measure_interval = 0.35
        ocr_interval = 1.2

        while self.running:
            if self.cap is None:
                break

            ok, frame = self.cap.read()

            if not ok or frame is None:
                time.sleep(0.03)
                continue

            now = time.time()

            if now - last_measure_time >= measure_interval:
                last_measure_time = now

                try:
                    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    result = measure_image(pil_img, detector)
                    self.latest_result = result

                    if now - last_ocr_time >= ocr_interval:
                        last_ocr_time = now
                        self.latest_tracking = recognize_tracking_number(pil_img)

                    if result.get("image") is not None:
                        self.latest_image = self.image_to_base64(result["image"])
                    else:
                        self.latest_image = self.image_to_base64(pil_img)

                except Exception as e:
                    raw_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    self.latest_image = self.image_to_base64(raw_img)
                    self.latest_result = {
                        "ok": False,
                        "message": f"摄像头检测异常：{e}",
                    }

            time.sleep(0.02)

    def get_frame(self):
        return {
            "running": self.running,
            "image": self.latest_image,
            "result": self.latest_result,
            "tracking": self.latest_tracking,
        }


camera_manager = CameraManager()
