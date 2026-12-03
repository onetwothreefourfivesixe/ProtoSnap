"""Build the training and evaluation set for the column-divider detector (line_segmentation/columns/).

Each face is stored as the detector sees it, all derived from the face resized to 1024 px on its long side (the line
model's default input):
  kernel, band   run6's kernel and band maps (stride 4), uint8 x 255
  gray           the resized face in grey at half resolution (stride 2), so thin ruled dividers survive
plus, for faces with columns, each divider as the gap between neighbouring columns, in stride-1 (resized) pixels.

Sources (group = the tablet, for the folds):
  ebl_columns   faces with >= 2 columns from the eBL column set (LINECROP_DATA_ROOT=tablet_data/ebl_columns; built
                with download_ebl.py --tablets, ebl_ground_truth, prepare_faces ebl). Obverse/reverse only. Dividers:
                columns ordered by x; the gap runs from the 90th percentile of the left column's line right ends to the
                10th percentile of the right column's left ends (annotations are often sparse, so the column's
                written extent is underestimated: the true divider lies somewhere in that gap). Pairs whose ranges
                overlap by more than 3% of the face width get no position (divider_ok = 0; the face still counts as
                having columns).
  ebl_single    single-column eBL faces (obverse/reverse, >= 80% of the side's lines annotated) of the main eBL
                'tune' split.
  cdli_single   CDLI priority sides paired with no QA flag, >= 4 ATF lines, >= 75% of them paired, no @column.
held out (fold = 'test' / 'cdli_cols', never trained on):
  ebl_test      as ebl_single but from the main eBL 'test' split (false-split rate), minus tablets in the column set.
  cdli_cols     CDLI sides whose ATF marks @column: column count known, divider position not.

Output: <out>/faces.csv (face, source, group, fold, n_columns, dividers JSON [[x_left, x_right, y0, y1], ...],
divider_ok, file, w, h, scale) and <out>/npz/<face>.npz. Folds 0-4 by tablet, column-set tablets dealt out
separately so each fold gets its share of positives.

    python -m line_segmentation.data.truth.columns_dataset [--out tablet_data/columns_dataset] [--limit N]
"""
import argparse
import csv
import json
import os
import zlib
from collections import defaultdict

import cv2
import numpy as np

from line_segmentation.linemodel.infer import load_model, predict_face
from line_segmentation.paths import EBL, LINE_WEIGHTS

COLS_ROOT = 'tablet_data/ebl_columns/ebl_tablets'
CDLI = 'tablet_data/cdli_priority_located'
LONG = 1024


def gaps(lines_csv, scale):
    """[[x_left, x_right, y0, y1], ...] per neighbouring column pair (resized pixels) and whether all are usable."""
    by = defaultdict(list)
    for r in csv.DictReader(open(lines_csv, encoding='utf-8')):
        by[r['column']].append([float(r[k]) for k in ('ax0', 'ay0', 'ax1', 'ay1')])
    cols = sorted((np.array(v) for v in by.values()), key=lambda v: np.median((v[:, 0] + v[:, 2]) / 2))
    out, ok = [], True
    xs = np.concatenate([c[:, [0, 2]].ravel() for c in cols]); width = xs.max() - xs.min()
    for a, b in zip(cols, cols[1:]):
        xl = np.percentile(np.maximum(a[:, 0], a[:, 2]), 90); xr = np.percentile(np.minimum(b[:, 0], b[:, 2]), 10)
        if xl > xr + 0.03 * width:
            ok = False
        lo, hi = min(xl, xr), max(xl, xr)
        y0 = max(a[:, [1, 3]].min(), b[:, [1, 3]].min()); y1 = min(a[:, [1, 3]].max(), b[:, [1, 3]].max())
        out.append([round(v * scale, 1) for v in (lo, hi, min(y0, y1), max(y0, y1))])
    return out, ok


def fold_of(group, k=5):
    return zlib.crc32(group.encode()) % k


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default='tablet_data/columns_dataset')
    ap.add_argument('--weights', default=LINE_WEIGHTS)
    ap.add_argument('--limit', type=int, default=None, help='per source, for a quick test')
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, 'npz'), exist_ok=True)

    items = []    # (face, source, group, n_columns, image path, lines csv or None, fold override)
    for f in csv.DictReader(open(f'{COLS_ROOT}/faces/faces.csv', encoding='utf-8')):
        if int(f['n_columns']) > 1 and f['side'] in ('obverse', 'reverse'):
            items.append((f['face'], 'ebl_columns', f['tablet'], int(f['n_columns']), f['file'],
                          f'{COLS_ROOT}/faces/lines/{f["face"]}.csv', None))
    col_tabs = {i[2] for i in items}
    split = {r['face']: r['split'] for r in csv.DictReader(open(f'{EBL}/split.csv'))}
    for f in csv.DictReader(open(f'{EBL}/faces/faces.csv', encoding='utf-8')):
        if f['n_columns'] != '1' or f['side'] not in ('obverse', 'reverse') or not f['coverage'] or float(f['coverage']) < 0.8:
            continue
        sp = split.get(f['face'])
        if sp == 'tune':
            items.append((f['face'], 'ebl_single', f['tablet'], 1, f['file'], None, None))
        elif sp == 'test' and f['tablet'] not in col_tabs:
            items.append((f['face'], 'ebl_test', f['tablet'], 1, f['file'], None, 'test'))
    seg = {s['side_id']: s for s in json.load(open(f'{CDLI}/segment_run6_hints/lines.json', encoding='utf-8'))['sides']}
    for s in csv.DictReader(open(f'{CDLI}/line_dataset_hints/sides.csv', encoding='utf-8')):
        if s['side_id'] not in seg:
            continue
        img = os.path.join(CDLI, 'segment_run6_hints', seg[s['side_id']]['image'])
        n_atf, n_pair = int(s['n_atf'] or 0), int(s['n_paired'] or 0)
        if s['columns'] == '2' or 'columns' in s['status']:
            items.append((s['side_id'], 'cdli_cols', s['p_number'], 2, img, None, 'cdli_cols'))
        elif (s['status'].startswith(('matched', 'aligned')) and not s['qa'] and n_atf >= 4 and n_pair >= 0.75 * n_atf
              and s['columns'] in ('1', '')):
            items.append((s['side_id'], 'cdli_single', s['p_number'], 1, img, None, None))
    if a.limit:
        per = defaultdict(int); keep = []
        for it in items:
            per[it[1]] += 1
            if per[it[1]] <= a.limit:
                keep.append(it)
        items = keep

    # folds: column-set tablets dealt round-robin in hash order, everything else by hash
    order = sorted(col_tabs, key=lambda t: zlib.crc32(t.encode()))
    col_fold = {t: i % 5 for i, t in enumerate(order)}

    model = load_model(a.weights, 'cuda')
    rows = []
    for n, (face, source, group, ncol, img, lines_csv, fold) in enumerate(items):
        im = cv2.imread(img)
        if im is None:
            print('unreadable', img); continue
        maps, s = predict_face(model, im, 'cuda', long_side=LONG)
        h, w = int(im.shape[0] * s), int(im.shape[1] * s)
        g = cv2.cvtColor(cv2.resize(im, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        np.savez_compressed(os.path.join(a.out, 'npz', face + '.npz'), gray=g,
                            kernel=(maps[0] * 255).astype(np.uint8), band=(maps[1] * 255).astype(np.uint8))
        div, ok = gaps(lines_csv, s) if lines_csv else ([], True)
        if fold is None:
            fold = col_fold[group] if group in col_fold else fold_of(group)
        rows.append(dict(face=face, source=source, group=group, fold=fold, n_columns=ncol, dividers=json.dumps(div),
                         divider_ok=int(ok and bool(div)), file=img, w=w, h=h, scale=round(s, 5)))
        if (n + 1) % 100 == 0:
            print(f'{n + 1}/{len(items)}', flush=True)
    with open(os.path.join(a.out, 'faces.csv'), 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    by = defaultdict(lambda: defaultdict(int))
    for r in rows:
        by[r['source']][str(r['fold'])] += 1
    for src, c in by.items():
        print(f'{src:12s} {sum(c.values()):5d}  ' + ' '.join(f'{k}:{v}' for k, v in sorted(c.items())))
    pos = [r for r in rows if r['source'] == 'ebl_columns']
    print(f'column faces with usable divider positions: {sum(r["divider_ok"] for r in pos)} of {len(pos)}; '
          f'dividers: {sum(len(json.loads(r["dividers"])) for r in pos if r["divider_ok"])}')


if __name__ == '__main__':
    main()
