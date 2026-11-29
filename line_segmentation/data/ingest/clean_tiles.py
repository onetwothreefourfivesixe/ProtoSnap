"""Black out the background inside photo tiles, so composite photographs read like ordinary fat crosses on black.

Some CDLI photographs (many Schøyen tablets, e.g. CUSAS 9 and 17) are built from rectangular photo tiles, one per view,
each showing the tablet on gravel, sand or cloth with a ruler, pasted onto black. The bright, textured tile background
joins all views into one in `--views auto` and gives the line model texture to read as lines. This module finds the
tiles and keeps only the tablet in each:

1. Tiles: components of non-black pixels whose outline lies mostly (> --min-straight) on runs of pixels in one exact
   row or column. A cut photo edge is exactly straight; a tablet's outline, even a rectangular tablet's, wobbles, so
   tablets on black score under 0.1 and tiles 0.35-1.0. Touching tiles form one group.
2. Tablet: GrabCut in each group, with the group's border ring as probable background and the rest as probable
   tablet. Each sizeable piece it keeps is replaced by its convex hull, so dents in the cut never remove written
   surface (tablets are close to convex). Everything else in the group is set to black.

Photographs without tiles are not touched. A cleaned copy is written only for photographs with tiles, and images.csv
lists every photograph with the file to segment (the cleaned copy or the original), for
`segment_images.py --list <out>/images.csv --id-col side_id --file-col file`.

    python -m line_segmentation.data.ingest.clean_tiles --photos <download>/photo --out <download>/photo_clean
    python -m line_segmentation.data.ingest.clean_tiles --photos <download>/photo --out /tmp/x --compare 20
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np


def exact_straight_share(cnt):
    """Share of the outline on runs of pixels in one exact row or column, each over 3% of the perimeter."""
    peri = cv2.arcLength(cnt, True)
    pts = cnt[:, 0, :]
    seg = np.roll(pts, -1, axis=0) - pts
    ln = np.abs(seg).sum(1)
    axis = (seg[:, 0] == 0) | (seg[:, 1] == 0)
    return ln[axis & (ln > 0.03 * peri)].sum() / max(peri, 1)


def tile_groups(img, dark=20, min_frac=0.005, min_straight=0.3):
    """Outlines of the photo tiles in a BGR image (touching tiles form one group)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m = (g > dark).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in cnts if cv2.contourArea(c) > min_frac * m.size and exact_straight_share(c) > min_straight]


def _fill(shape, cnt, x, y):
    comp = np.zeros(shape, np.uint8)
    cv2.drawContours(comp, [(cnt - [x, y]).astype(np.int32)], -1, 1, -1)
    return comp


def tablet_mask(img, cnt, work=900, ring_frac=0.012, iters=6):
    """(x, y, w, h) of the group's bounding box and a 0/1 mask of the tablet within it."""
    x, y, w, h = cv2.boundingRect(cnt)
    crop = img[y:y + h, x:x + w]
    s = min(1.0, work / max(h, w))
    t = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else crop.copy()
    th, tw = t.shape[:2]
    comp = _fill((h, w), cnt, x, y)
    comp = cv2.resize(comp, (tw, th), interpolation=cv2.INTER_NEAREST) if s < 1 else comp
    ring = max(3, int(ring_frac * max(th, tw)))
    # outside the image counts as background, or a tile filling its box would get no ring at all
    inner = cv2.erode(comp, np.ones((2 * ring + 1, 2 * ring + 1), np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0)
    gc = np.full((th, tw), cv2.GC_BGD, np.uint8)
    gc[comp == 1] = cv2.GC_PR_BGD
    gc[inner == 1] = cv2.GC_PR_FGD
    cv2.grabCut(t, gc, None, np.zeros((1, 65)), np.zeros((1, 65)), iters, cv2.GC_INIT_WITH_MASK)
    fgm = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    fgm = cv2.morphologyEx(fgm, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fgm, 8)
    out = np.zeros_like(fgm)
    for i in range(1, n):                            # one hull per piece: a group can hold several tiles
        if st[i, 4] >= 0.01 * comp.sum():
            cv2.fillConvexPoly(out, cv2.convexHull(cv2.findNonZero((lab == i).astype(np.uint8))), 1)
    out &= comp
    return (x, y, w, h), (cv2.resize(out, (w, h), interpolation=cv2.INTER_NEAREST) if s < 1 else out)


def clean(img, min_straight=0.3):
    """The image with the background inside every tile set to black, and the number of tile groups."""
    out = img.copy()
    groups = tile_groups(img, min_straight=min_straight)
    for c in groups:
        try:
            (x, y, w, h), m = tablet_mask(img, c)
        except cv2.error:                            # GrabCut failed: leave this group as it is
            continue
        out[y:y + h, x:x + w][(_fill((h, w), c, x, y) == 1) & (m == 0)] = 0
    return out, len(groups)


def _one(args):
    src, out_dir, min_straight, compare = args
    img = cv2.imread(src)
    if img is None:
        return src, -1, ''
    res, n = clean(img, min_straight)
    stem = os.path.splitext(os.path.basename(src))[0]
    if not n:
        return src, 0, src
    if compare:
        s = 900 / max(img.shape[:2])
        cv2.imwrite(os.path.join(out_dir, stem + '_cmp.jpg'),
                    np.hstack([cv2.resize(img, None, fx=s, fy=s), cv2.resize(res, None, fx=s, fy=s)]))
        return src, n, src
    dst = os.path.join(out_dir, stem + '.jpg')
    cv2.imwrite(dst, res, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return src, n, dst


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--photos', required=True, help='folder of photographs')
    ap.add_argument('--out', required=True)
    ap.add_argument('--min-straight', type=float, default=0.3)
    ap.add_argument('--compare', type=int, default=0, help='only write before/after images of the first N tiled photos')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(os.path.join(a.photos, f) for f in os.listdir(a.photos)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif', '.tiff')))
    rows, n_tiled = [], 0
    with ProcessPoolExecutor(a.workers) as ex:
        for src, n, dst in ex.map(_one, [(f, a.out, a.min_straight, a.compare) for f in files], chunksize=4):
            if n < 0:
                print(f'{src}: unreadable, skipped')
                continue
            n_tiled += n > 0
            rows.append({'side_id': os.path.splitext(os.path.basename(src))[0], 'file': os.path.abspath(dst),
                         'tile_groups': n})
            if a.compare and n_tiled >= a.compare:
                break
    if not a.compare:
        with open(os.path.join(a.out, 'images.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=['side_id', 'file', 'tile_groups'])
            w.writeheader()
            w.writerows(rows)
    print(f'{len(rows)} photographs, {n_tiled} with tiles cleaned -> {a.out}')


if __name__ == '__main__':
    main()
