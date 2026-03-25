from __future__ import annotations

import io

from PIL import Image, ImageDraw, ImageFont

from schemas.detection import PersonDetection

BOX_COLOR = (0, 120, 255)
LABEL_BG_COLOR = (0, 120, 255)
LABEL_TEXT_COLOR = (255, 255, 255)
GREEN = (0, 200, 80)
OVERLAY_BG = (0, 0, 0)
OVERLAY_TEXT = (255, 255, 255)


_FONT_PATHS = [
    "/System/Library/Fonts/Helvetica.ttc",               # macOS
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",   # Debian/Ubuntu
    "C:/Windows/Fonts/arial.ttf",                        # Windows
]


def _get_font(size: int) -> ImageFont.ImageFont:
    for path in _FONT_PATHS:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def annotate_image(
    image: Image.Image,
    detections: list[PersonDetection],
) -> bytes:
    if not isinstance(image, Image.Image):
        raise ValueError("image must be a PIL Image")

    img = image.convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size

    font_size = max(12, w // 60)
    overlay_font_size = max(14, w // 40)
    font = _get_font(font_size)
    overlay_font = _get_font(overlay_font_size)
    box_thickness = max(2, w // 400)

    if len(detections) == 0:
        draw.rectangle([(0, 0), (w - 1, h - 1)], outline=GREEN, width=box_thickness)
        label = "Queue Clear"
        bbox = draw.textbbox((0, 0), label, font=overlay_font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = (w - tw) // 2
        ty = h // 2
        draw.rectangle([(tx - 8, ty - 8), (tx + tw + 8, ty + th + 8)], fill=GREEN)
        draw.text((tx, ty), label, fill=OVERLAY_TEXT, font=overlay_font)
    else:
        for det in detections:
            cx, cy = det.bbox.x, det.bbox.y
            bw, bh = det.bbox.width, det.bbox.height
            x1 = int(cx - bw / 2)
            y1 = int(cy - bh / 2)
            x2 = int(cx + bw / 2)
            y2 = int(cy + bh / 2)

            draw.rectangle([(x1, y1), (x2, y2)], outline=BOX_COLOR, width=box_thickness)

            label = str(det.index)
            lbbox = draw.textbbox((0, 0), label, font=font)
            lw, lh = lbbox[2] - lbbox[0], lbbox[3] - lbbox[1]
            lx = x1
            ly = max(y1 - lh - 4, 0)
            draw.rectangle([(lx, ly), (lx + lw + 6, ly + lh + 4)], fill=LABEL_BG_COLOR)
            draw.text((lx + 3, ly + 2), label, fill=LABEL_TEXT_COLOR, font=font)

        overlay_text = f"People in queue: {len(detections)}"
        obbox = draw.textbbox((0, 0), overlay_text, font=overlay_font)
        ow, oh = obbox[2] - obbox[0], obbox[3] - obbox[1]
        draw.rectangle([(0, 0), (ow + 20, oh + 20)], fill=OVERLAY_BG)
        draw.text((10, 10), overlay_text, fill=OVERLAY_TEXT, font=overlay_font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
