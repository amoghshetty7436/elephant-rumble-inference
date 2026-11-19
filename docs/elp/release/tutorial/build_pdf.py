"""Mark the filled-in window with numbers, then print both tutorials to PDF (Playwright Chromium)."""
import os
import shutil
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
SHOTS = os.path.join(os.path.dirname(HERE), "shots")
dst = os.path.join(HERE, "shots")
os.makedirs(dst, exist_ok=True)
for f in os.listdir(SHOTS):
    shutil.copy(os.path.join(SHOTS, f), dst)

# numbered marks in a margin on the left of the filled-in window, level with each step's row
im = Image.open(os.path.join(dst, "2_window_filled.png")).convert("RGB")
M = 34
out = Image.new("RGB", (im.width + M, im.height), "white")
out.paste(im, (M, 0))
d = ImageDraw.Draw(out)
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
for n, y in ((1, 65), (2, 118), (3, 167), (4, 216), (5, 270), (6, 346)):
    d.ellipse((5, y - 12, 29, y + 12), fill="#d92d20")
    d.text((17, y), str(n), fill="white", font=font, anchor="mm")
out.save(os.path.join(dst, "2_window_filled_marked.png"))

