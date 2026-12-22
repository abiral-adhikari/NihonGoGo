"""Bound EasyOCR regions to the panel and fit each English line to its box."""
import textwrap
from PIL import ImageDraw, ImageFont


def regions(detections, size):
    width, height = size
    boxes = set()
    for corners, _, _ in detections:
        x, y = zip(*corners)
        left, top = max(0, int(min(x))), max(0, int(min(y)))
        right, bottom = min(width, int(max(x)) + 1), min(height, int(max(y)) + 1)
        if right - left >= 6 and bottom - top >= 6:
            boxes.add((left, top, right, bottom))
    return sorted((box for box in boxes if not any(
        a <= box[0] and b <= box[1] and c >= box[2] and d >= box[3]
        for a, b, c, d in boxes - {box})), key=lambda box: (box[1], -box[0]))


def paint(image, box, text):
    x, y, right, bottom = box
    width, height = right - x, bottom - y
    draw = ImageDraw.Draw(image)
    for size in range(min(height, 42), 5, -1):
        font = ImageFont.load_default(size=size)
        wrapped = textwrap.fill(text, width=max(1, int(width / (size * .6))))
        a, b, c, d = draw.multiline_textbbox((0, 0), wrapped, font=font, spacing=1)
        if c - a <= width and d - b <= height:
            draw.rectangle((x, y, right - 1, bottom - 1), fill="white")
            draw.multiline_text((x - a, y - b), wrapped, fill="black", font=font, spacing=1)
            return
    # Keep tiny regions intact. The full translation remains available in the table.
