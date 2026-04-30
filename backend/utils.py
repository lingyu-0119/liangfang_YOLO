import base64
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from io import BytesIO
from pathlib import Path


_FONT_CACHE = None


def mm_to_cm(mm):
    return round(float(mm) / 10.0, 1)


def fmt_cm(mm):
    return f"{mm_to_cm(mm):.1f} cm"


def normalize_class_name(name: str):
    return str(name).strip().lower().replace(" ", "").replace("-", "").replace("_", "")


def pil_to_bgr(image: Image.Image):
    return cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def bgr_to_pil(frame):
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def image_to_base64(image: Image.Image):
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def get_font(size=28):
    global _FONT_CACHE

    if _FONT_CACHE is not None:
        return _FONT_CACHE

    candidates = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]

    for p in candidates:
        if Path(p).exists():
            try:
                _FONT_CACHE = ImageFont.truetype(p, size=size)
                return _FONT_CACHE
            except Exception:
                pass

    _FONT_CACHE = ImageFont.load_default()
    return _FONT_CACHE


def draw_text_panel(frame, lines):
    """
    中文安全绘制。
    修复 cv2.putText 中文显示成 ???? 的问题。
    """
    if frame is None:
        return frame

    img = bgr_to_pil(frame).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    font = get_font(28)

    x = 24
    y = 24
    gap = 38
    pad_x = 14
    pad_y = 12

    max_w = 0
    for text in lines:
        box = draw.textbbox((0, 0), str(text), font=font)
        max_w = max(max_w, box[2] - box[0])

    panel_w = min(img.width - 20, max_w + pad_x * 2)
    panel_h = len(lines) * gap + pad_y * 2

    draw.rounded_rectangle(
        [x, y, x + panel_w, y + panel_h],
        radius=10,
        fill=(0, 0, 0, 150),
        outline=(0, 255, 80, 180),
        width=2,
    )

    for i, text in enumerate(lines):
        tx = x + pad_x
        ty = y + pad_y + i * gap
        s = str(text)

        draw.text((tx + 1, ty + 1), s, font=font, fill=(0, 0, 0, 255))
        draw.text((tx, ty), s, font=font, fill=(0, 255, 80, 255))

    merged = Image.alpha_composite(img, overlay).convert("RGB")
    return pil_to_bgr(merged)