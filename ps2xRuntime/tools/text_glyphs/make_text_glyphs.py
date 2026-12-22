"""Builds text_glyphs.txt + text_glyphs.png (see runtime/gs/gs_text_glyphs.h) for games that build each
message as its own texture from a fixed letter grid.

Every message texture dumped from the game (PS2X_TEX_DUMP_DIR) that the HD pack also has gives exact pairs:
each original letter cell, by its pixels, next to the pack's HD drawing of the same cell. Letters that occur
in several messages get the most typical of their HD drawings.

usage: make_text_glyphs.py --pack HD_PACK_DIR --clut HEX --out OUT_DIR DUMP_DIR [DUMP_DIR ...]
       [--cell 26 28] [--scale 4]
Rerun with more dump folders to cover more letters; the runtime logs messages with letters it lacks.
"""
import argparse
import glob
import os

import numpy as np
from PIL import Image

COLUMNS = 16


def fnv1a(data):
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pack', required=True)
    ap.add_argument('--clut', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cell', type=int, nargs=2, default=(26, 28))
    ap.add_argument('--scale', type=int, default=4)
    ap.add_argument('dumps', nargs='+')
    a = ap.parse_args()
    cw, ch = a.cell
    s = a.scale
    clut = a.clut.lower()

    pack = {}
    for f in glob.glob(os.path.join(a.pack, '**', '*'), recursive=True):
        base, ext = os.path.splitext(os.path.basename(f))
        if ext.lower() in ('.png', '.dds'):
            pack.setdefault(base.lower(), f)

    hd_cells = {}  # cell bytes -> list of HD cells
    messages = set()
    for d in a.dumps:
        for f in glob.glob(os.path.join(d, '*-%s-*.png' % clut)):
            base = os.path.splitext(os.path.basename(f))[0].lower()
            if base in messages or base not in pack:
                continue
            messages.add(base)
            nat = np.array(Image.open(f).convert('RGBA'))
            hd = np.array(Image.open(pack[base]).convert('RGBA'))
            if hd.shape[0] != nat.shape[0] * s or hd.shape[1] != nat.shape[1] * s:
                continue
            for y in range(0, nat.shape[0] - ch + 1, ch):
                for x in range(0, nat.shape[1] - cw + 1, cw):
                    c = nat[y:y + ch, x:x + cw]
                    if not c.any():
                        continue
                    hd_cells.setdefault(c.tobytes(), []).append(hd[y * s:(y + ch) * s, x * s:(x + cw) * s])

    keys = sorted(hd_cells, key=lambda k: -len(hd_cells[k]))
    rows = (len(keys) + COLUMNS - 1) // COLUMNS
    atlas = np.zeros((max(rows, 1) * ch * s, COLUMNS * cw * s, 4), np.uint8)
    lines = ['# made by make_text_glyphs.py from %d messages' % len(messages),
             'cell %d %d %d' % (cw, ch, s), 'clut %s' % clut]
    for i, k in enumerate(keys):
        stack = np.stack(hd_cells[k]).astype(np.float32)
        mean = stack.mean(0)
        best = int(np.argmin(np.abs(stack - mean).mean((1, 2, 3))))
        y, x = (i // COLUMNS) * ch * s, (i % COLUMNS) * cw * s
        atlas[y:y + ch * s, x:x + cw * s] = hd_cells[k][best]
        lines.append('glyph %016x %d' % (fnv1a(k), i))
    os.makedirs(a.out, exist_ok=True)
    Image.fromarray(atlas).save(os.path.join(a.out, 'text_glyphs.png'))
    with open(os.path.join(a.out, 'text_glyphs.txt'), 'w', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')
    print('%d letters from %d messages -> %s' % (len(keys), len(messages), a.out))


if __name__ == '__main__':
    main()
