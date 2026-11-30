"""Training labels for the line model from CDLI sides whose predicted lines were confirmed by a transliteration.

Input: the output of report/pair_cdli_atf.py (sides.csv, tablets.csv) and the segment_images.py run it paired
(lines.json, views/). A side becomes a training face only when its labels are complete, because unlabelled writing
would be learnt as background:
  - status in --statuses (default: the in-order statuses matched, matched_fragments and their _running forms: every
    ATF line of the side has a predicted line and every predicted line has an ATF line)
  - no QA flag (qa empty: no crossing lines, no line split into side-by-side pieces)
  - at least --min-lines lines (default 2: a one-line side agrees with its ATF count by chance too easily)
  - every line's score at least --min-score (0.6), and --min-score-running (0.7) for ATF numbered straight through,
    whose obverse/reverse split is the weaker match. On 12 hand-checked label faces, the two wrong ones (a ruler read
    as a line; scattered pieces on a sparse surface) both had a running-text line scoring 0.52-0.55
  - not turned by segment_images --orient auto, unless --allow-turned: a wrong turn (P251092's reverse was turned
    although its text runs across) gives a line across the real writing that still matches a short ATF count
The labels are the model's own lines, so they mostly confirm what it already does; what they add is the photo style
(CDLI fat crosses, periods not in the eBL set) and, on sides segmented again at a larger size with --hints, dense
writing read correctly at the larger size but labelled at the side's own size.

Faces listed in --exclude (default line_segmentation/data/truth/cdli_pseudo_label_exclude.csv, columns face, reason) are left out: the
review of every label face of the first run (2026-11-29) found 7 of 52 wrong.

Tablets are split once into train and test (by tablet, --test-frac, --seed). Only train tablets give labels; the test
tablets are for eval/cdli_pairing_summary.py, which scores all of their sides, not only the easy ones.

Output (--out):
  split.csv            p_number, split (train/test) for every photographed tablet of the list
  test_photos.csv      side_id, file: the photographs of the test tablets, for segment_images.py --list ... --root .
  faces.csv            face, tablet, file, source, n_lines, status, rescaled, rotation_deg
  faces/<side>.png     the view, turned upright when segment_images turned it (rotation_deg)
  lines/<side>.csv     one row per line in the eBL truth format (read_segments): ax0, ay0, ax1, ay1, thickness,
                       column, line_index, line_label; thickness = 0.6 x the side's median line spacing, as for the
                       Old Assyrian hand labels

    python -m line_segmentation.data.truth.cdli_pseudo_labels \\
        --pairs tablet_data/cdli_priority_located/line_dataset_hints \\
        --seg tablet_data/cdli_priority_located/segment_run6_hints/lines.json \\
        --photo-root tablet_data/cdli_priority_located --out tablet_data/cdli_priority_located/pseudo_labels
"""
import argparse
import csv
import json
import os
import random
from collections import Counter

import cv2
import numpy as np

STATUSES = ('matched', 'matched_fragments', 'matched_running', 'matched_fragments_running')
ROTATE = {90: cv2.ROTATE_90_CLOCKWISE, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def turn_points(pts, rot, W, H):
    """Points in a W x H view -> the view turned rot degrees clockwise (the inverse of segment_images.unrotate)."""
    pts = np.asarray(pts, float)
    if rot == 90:
        return np.stack([H - pts[:, 1], pts[:, 0]], axis=1)
    if rot == 270:
        return np.stack([pts[:, 1], W - pts[:, 0]], axis=1)
    return pts


def split_tablets(tablets, test_frac, seed):
    t = sorted(tablets)
    random.Random(seed).shuffle(t)
    n = int(round(test_frac * len(t)))
    return {p: ('test' if i < n else 'train') for i, p in enumerate(t)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--pairs', required=True, help='pair_cdli_atf.py output folder (sides.csv, tablets.csv, lines.csv)')
    ap.add_argument('--seg', required=True, help='the lines.json those pairs were made from')
    ap.add_argument('--out', required=True)
    ap.add_argument('--photo-root', required=True, help='download folder that the photo paths in tablets.csv are relative to')
    ap.add_argument('--test-frac', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--statuses', nargs='+', default=list(STATUSES))
    ap.add_argument('--allow-flagged', action='store_true', help='also use sides with QA flags (not recommended)')
    ap.add_argument('--exclude', default='line_segmentation/data/truth/cdli_pseudo_label_exclude.csv', help='faces rejected on review')
    ap.add_argument('--min-lines', type=int, default=2)
    ap.add_argument('--min-score', type=float, default=0.6)
    ap.add_argument('--min-score-running', type=float, default=0.7)
    ap.add_argument('--allow-turned', action='store_true', help='also use sides segment_images turned by 90 degrees')
    a = ap.parse_args()

    seg = json.load(open(a.seg, encoding='utf-8'))
    seg_dir = os.path.dirname(os.path.abspath(a.seg))
    sides = {s['side_id']: s for s in seg['sides']}
    tabs = list(csv.DictReader(open(os.path.join(a.pairs, 'tablets.csv'), encoding='utf-8')))
    period = {t['p_number']: (t['period'] or 'unknown').split(' (')[0] for t in tabs}
    split_path = os.path.join(a.out, 'split.csv')
    if os.path.exists(split_path):                     # keep an existing split, so test tablets never move
        split = {r['p_number']: r['split'] for r in csv.DictReader(open(split_path, encoding='utf-8'))}
        print(f'kept the existing split in {split_path}')
    else:
        split = split_tablets([t['p_number'] for t in tabs if t['photo']], a.test_frac, a.seed)
    for d in ('faces', 'lines'):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    with open(split_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['p_number', 'split'])
        w.writerows(sorted(split.items()))

    photo = {t['p_number']: t['photo'] for t in tabs}
    with open(os.path.join(a.out, 'test_photos.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['side_id', 'file'])
        for p, sp in sorted(split.items()):
            if sp == 'test' and photo.get(p):
                w.writerow([p, os.path.join(a.photo_root, photo[p])])      # relative to the repo root: --root .

    labels = {}
    for r in csv.DictReader(open(os.path.join(a.pairs, 'lines.csv'), encoding='utf-8')):
        labels[(r['side_id'], int(r['order']))] = r['atf_label']

    excluded = set()
    if a.exclude and os.path.exists(a.exclude):
        excluded = {r['face'] for r in csv.DictReader(open(a.exclude, encoding='utf-8'))}
    rows, skipped = [], Counter()
    for r in csv.DictReader(open(os.path.join(a.pairs, 'sides.csv'), encoding='utf-8')):
        p, sid = r['p_number'], r['side_id']
        if split.get(p) != 'train':
            skipped['test tablet' if split.get(p) == 'test' else 'not in split'] += 1
            continue
        if r['status'] not in a.statuses:
            skipped['status'] += 1
            continue
        if r['qa'] and not a.allow_flagged:
            skipped['qa flag'] += 1
            continue
        if sid in excluded:
            skipped['excluded on review'] += 1
            continue
        s = sides[sid]
        if len(s['lines']) < a.min_lines:
            skipped['fewer than --min-lines'] += 1
            continue
        need = a.min_score_running if r['status'].endswith('_running') else a.min_score
        if min(l['score'] for l in s['lines']) < need:
            skipped['low line score'] += 1
            continue
        if int(s.get('rotation_deg') or 0) and not a.allow_turned:
            skipped['turned'] += 1
            continue
        img = cv2.imread(os.path.join(seg_dir, s['image']))
        if img is None or not s['lines']:
            skipped['no image or lines'] += 1
            continue
        H, W = img.shape[:2]
        rot = int(s.get('rotation_deg') or 0)
        if rot:
            img = cv2.rotate(img, ROTATE[rot])
        lines = []
        for ln in s['lines']:
            (x0, y0), (x1, y1) = turn_points(ln['baseline'], rot, W, H)
            if x1 < x0:
                x0, y0, x1, y1 = x1, y1, x0, y0
            lines.append(dict(ax0=x0, ay0=y0, ax1=x1, ay1=y1, order=ln['order']))
        lines.sort(key=lambda l: (l['ay0'] + l['ay1']) / 2)
        ys = [(l['ay0'] + l['ay1']) / 2 for l in lines]
        gaps = [b - a for a, b in zip(ys, ys[1:]) if b - a > 0]
        thick = 0.6 * float(np.median(gaps)) if gaps else 0.45 * img.shape[0]
        face = sid
        cv2.imwrite(os.path.join(a.out, 'faces', face + '.png'), img)
        with open(os.path.join(a.out, 'lines', face + '.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['column', 'line_index', 'line_label', 'ax0', 'ay0', 'ax1', 'ay1', 'thickness'])
            for i, l in enumerate(lines):
                w.writerow(['single', i, labels.get((sid, l['order']), ''), round(l['ax0'], 1), round(l['ay0'], 1),
                            round(l['ax1'], 1), round(l['ay1'], 1), round(thick, 1)])
        rows.append(dict(face=face, tablet=p, file=os.path.join(a.out, 'faces', face + '.png'),
                         source='cdli-' + period.get(p, 'unknown').replace(' ', '_'), n_lines=len(lines),
                         status=r['status'], rescaled=int('hint' in s), rotation_deg=rot))
    with open(os.path.join(a.out, 'faces.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['face', 'tablet', 'file', 'source', 'n_lines', 'status', 'rescaled', 'rotation_deg'])
        w.writeheader()
        w.writerows(rows)
    n_test = sum(v == 'test' for v in split.values())
    print(f'split: {len(split) - n_test} train / {n_test} test tablets; {len(rows)} label faces '
          f'({sum(r["n_lines"] for r in rows)} lines, {len({r["tablet"] for r in rows})} tablets, '
          f'{sum(r["rescaled"] for r in rows)} rescaled); skipped sides: {dict(skipped)} -> {a.out}')


if __name__ == '__main__':
    main()
