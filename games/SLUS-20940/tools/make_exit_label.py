"""Draws the "Exit Game" lettering for the main menu as a distance field (zz_exit_label.inc).

Usage: python make_exit_label.py <serif.ttf> <output.inc>
The field covers one 144x32 menu label at 2 texels per label pixel. 128 is the letter edge and each step
is 1/12 label pixel, inside positive. No game data is involved.
"""
import base64
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, TEXELS, FINE = 144, 32, 2, 16
CAP, BASELINE = 18.5, 25.6  # label pixels

font_path, out_path = sys.argv[1:3]
size = 100
font = ImageFont.truetype(font_path, size)
top, bottom = font.getbbox("E", anchor="ls")[1::2]
font = ImageFont.truetype(font_path, round(size * CAP * FINE / (bottom - top)))
image = Image.new("L", (W * FINE, H * FINE))
ImageDraw.Draw(image).text((W * FINE / 2, BASELINE * FINE), "Exit Game", 255, font=font, anchor="ms")
inside = np.asarray(image) > 127

edge = np.zeros_like(inside)
edge[1:] |= inside[1:] != inside[:-1]
edge[:, 1:] |= inside[:, 1:] != inside[:, :-1]
ey, ex = np.nonzero(edge)
step = FINE // TEXELS
field = np.empty((H * TEXELS, W * TEXELS), np.uint8)
for row in range(field.shape[0]):
    y = row * step + step / 2
    x = np.arange(field.shape[1]) * step + step / 2
    distance = np.sqrt(((ex[None] - x[:, None]) ** 2 + (ey[None] - y) ** 2).min(1)) / FINE
    sign = np.where(inside[int(y), x.astype(int)], 1, -1)
    field[row] = np.clip(np.rint(128 + sign * distance * 12), 0, 255)

text = base64.b64encode(field.tobytes()).decode()
with open(out_path, "w", newline="\n") as out:
    out.write("// Made by games/SLUS-20940/tools/make_exit_label.py; do not edit.\n")
    for i in range(0, len(text), 108):
        out.write('"%s"\n' % text[i:i + 108])
