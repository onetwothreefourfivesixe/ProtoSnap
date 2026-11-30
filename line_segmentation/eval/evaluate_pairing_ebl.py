"""How well predicted lines pair with transliteration lines, on eBL test faces where the true pairing is known.

Faces: eBL faces of the test split with one column and every transliterated line annotated (coverage >= 0.999). Each
predicted line's true transliteration line is the truth line whose centre height is within 0.35 x the face's line
pitch of the predicted line's centre. Pairing is report/align_lines.align with each truth line's sign count as the
ATF sign count, as report/pair_cdli_atf.py pairs CDLI sides. Reported: precision (paired lines given the right line)
and recall (truth lines paired correctly), for equal counts alone and for the aligner, by count difference, and for
sides with and without QA flags.

    # 1. write the face list and hints once
    python -m line_segmentation.eval.evaluate_pairing_ebl --write-inputs output/line_segmentation/pairing_ebl
    # 2. segment them with the model to score (add --hints for the hinted pipeline)
    python -m line_segmentation.segment.segment_images --list output/line_segmentation/pairing_ebl/faces.csv \\
        --hints output/line_segmentation/pairing_ebl/hints.csv --weights <model.pt> --out <run folder>
    # 3. score
    python -m line_segmentation.eval.evaluate_pairing_ebl --seg <run folder>/lines.json
"""
import argparse
import collections
import csv
import json
import os

import numpy as np

from line_segmentation.paths import EBL
from line_segmentation.report.align_lines import align, qa_flags


def test_faces():
    split = {r['face']: r['split'] for r in csv.DictReader(open(f'{EBL}/split.csv'))}
    return [r for r in csv.DictReader(open(f'{EBL}/faces/faces.csv'))
            if split.get(r['face']) == 'test' and r['n_columns'] == '1' and r['coverage'] and float(r['coverage']) >= 0.999]


def truth_lines(face):
    """(centre heights, sign counts) of the face's truth lines in reading order (pieces of one line joined)."""
    by, signs = collections.defaultdict(list), collections.Counter()
    for r in csv.DictReader(open(f'{EBL}/faces/lines/{face}.csv')):
        i = int(r['line_index'])
        by[i].append((float(r['ay0']) + float(r['ay1'])) / 2)
        signs[i] += int(r['n_signs'] or 0)
    order = sorted(by)
    return [float(np.mean(by[i])) for i in order], [signs[i] for i in order]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--write-inputs', help='write faces.csv and hints.csv (truth line counts) to this folder and stop')
    ap.add_argument('--seg', help='lines.json of segment_images.py run on faces.csv')
    ap.add_argument('--no-lengths', action='store_true', help='align on spacing only (no sign counts)')
    ap.add_argument('--min-margin', type=float, default=None, help='aligner margin (default: align_lines default)')
    ap.add_argument('--w-len', type=float, default=None, help='aligner line-length weight (default: align_lines default)')
    a = ap.parse_args()
    faces = test_faces()
    if a.write_inputs:
        os.makedirs(a.write_inputs, exist_ok=True)
        with open(os.path.join(a.write_inputs, 'faces.csv'), 'w', newline='') as f, \
                open(os.path.join(a.write_inputs, 'hints.csv'), 'w', newline='') as h:
            fw, hw = csv.writer(f), csv.writer(h)
            fw.writerow(['side_id', 'file']); hw.writerow(['image', 'role', 'lines'])
            for r in faces:
                fw.writerow([r['face'], os.path.abspath(r['file'])])
                hw.writerow([r['face'], 'whole', len(truth_lines(r['face'])[0])])
        print(f'{len(faces)} faces -> {a.write_inputs}/faces.csv, hints.csv')
        return
    if not a.seg:
        ap.error('--seg or --write-inputs')
    info = {r['face']: r for r in faces}
    c = collections.Counter()
    by_diff = collections.defaultdict(collections.Counter)
    for s in json.load(open(a.seg, encoding='utf-8'))['sides']:
        f = info.get(s['side_id'])
        if f is None:
            continue
        truth, signs = truth_lines(s['side_id'])
        m, lines = len(truth), s['lines']
        pitch = float(f['pitch_px'] or 0) or 50.0
        true = {}
        for l in lines:
            yc = (l['baseline'][0][1] + l['baseline'][1][1]) / 2
            d, j = min((abs(yc - t), j) for j, t in enumerate(truth))
            true[id(l)] = j if d < 0.35 * pitch else None
        diff = max(-4, min(4, len(lines) - m))
        c['truth'] += m; c['faces'] += 1
        by_diff[diff]['truth'] += m; by_diff[diff]['faces'] += 1
        if len(lines) == m:
            for i, l in enumerate(sorted(lines, key=lambda l: l['order'])):
                c['exact_paired'] += 1; c['exact_right'] += true[id(l)] == i
        kw = {k: v for k, v in (('min_margin', a.min_margin), ('w_len', a.w_len)) if v is not None}
        res, _ = align([lines], m, atf_signs=None if a.no_lengths else signs, **kw)
        flag = 'flagged' if qa_flags(lines) else 'clean'
        for l in lines:
            idx = res[id(l)][0]
            if idx is None:
                continue
            ok = true[id(l)] == idx
            c['al_paired'] += 1; c['al_right'] += ok
            c[flag + '_paired'] += 1; c[flag + '_right'] += ok
            by_diff[diff]['paired'] += 1; by_diff[diff]['right'] += ok

    def pr(right, paired):
        return f'{right}/{paired} right ({right / max(1, paired):.1%} precision), recall {right / max(1, c["truth"]):.1%}'
    print(f'{c["faces"]} faces, {c["truth"]} transliteration lines')
    print('equal counts only :', pr(c['exact_right'], c['exact_paired']))
    print('aligner           :', pr(c['al_right'], c['al_paired']))
    for k in ('clean', 'flagged'):
        print(f'  {k:7s} sides    : {c[k + "_right"]}/{c[k + "_paired"]} right ({c[k + "_right"] / max(1, c[k + "_paired"]):.1%})')
    for d in sorted(by_diff):
        b = by_diff[d]
        print(f'  predicted - truth = {d:+d}: {b["faces"]:3d} faces, {b["right"]}/{b["paired"]} paired right of {b["truth"]} lines')


if __name__ == '__main__':
    main()
