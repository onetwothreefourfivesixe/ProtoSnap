"""Choose CDLI sides to mark by hand and write them for the line editor (line_editor/server.py).

Candidates: obverse/reverse sides of the train tablets of data/truth/cdli_pseudo_labels.py's split (test tablets are
never offered) whose pairing failed (count_mismatch or aligned, running or not), with a single-column, non-partial
ATF, and not already a label face. Order: dense sides (rescaled by --hints) and the others alternate, each list by
how far the predicted line count is off. Each side is turned upright when segment_images turned it, and pre-filled with the predicted lines.

Output (--out, default tablet_data/cdli_priority_located/hand_labels):
  tasks.json      [{side, tablet, img, w, h, rotation_deg, role, n_atf, atf_scope, atf:[[label, text]], lines:[[x0,y0,x1,y1]]}]
  img/<side>.jpg  the upright view

    python -m line_segmentation.data.truth.line_editor.prepare --n 60

--review columns writes a second task list (default out: hand_labels_columns) for marking column dividers: sides of
any tablet (train or test; the split is recorded) that may be written in columns, round-robin over four kinds of
evidence: the transliteration marks @column; the divider detector scored >= 1.5 (segment/columns.py, from the run in
--cols-seg); the QA flag `pieces`; at least 1.6 times as many transliteration lines as lines found. A fifth of the
list are ordinary sides with none of these, so that the marks also say what a side without columns looks like.

    python -m line_segmentation.data.truth.line_editor.prepare --review columns --n 120
    python -m line_segmentation.data.truth.line_editor.server --data tablet_data/cdli_priority_located/hand_labels_columns
"""
import argparse
import csv
import json
import os
import random

import cv2

from line_segmentation.data.truth.cdli_pseudo_labels import ROTATE, turn_points

ROOT = 'tablet_data/cdli_priority_located'
FAILED = ('count_mismatch', 'aligned', 'count_mismatch_running', 'aligned_running')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--pairs', default=f'{ROOT}/line_dataset_hints')
    ap.add_argument('--seg', default=f'{ROOT}/segment_run6_hints/lines.json')
    ap.add_argument('--split', default=f'{ROOT}/pseudo_labels/split.csv')
    ap.add_argument('--labels', default=f'{ROOT}/pseudo_labels/faces.csv', help='label faces already made automatically')
    ap.add_argument('--out', default=f'{ROOT}/hand_labels')
    ap.add_argument('--n', type=int, default=60)
    ap.add_argument('--review', choices=['lines', 'columns'], default='lines')
    ap.add_argument('--cols-seg', default=f'{ROOT}/segment_run6_hints_cols/lines.json',
                    help='a segment_images.py --columns hinted run, for the divider scores (columns review)')
    ap.add_argument('--hints', default=f'{ROOT}/hints.csv', help='for the transliteration column counts')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--include', nargs='*', default=[], help='P-numbers whose obverse and reverse are always in the columns review')
    a = ap.parse_args()
    if a.review == 'columns' and a.out == f'{ROOT}/hand_labels':
        a.out = f'{ROOT}/hand_labels_columns'

    seg = json.load(open(a.seg, encoding='utf-8'))
    seg_dir = os.path.dirname(os.path.abspath(a.seg))
    sides = {s['side_id']: s for s in seg['sides']}
    train = {r['p_number'] for r in csv.DictReader(open(a.split, encoding='utf-8')) if r['split'] == 'train'}
    have = {r['face'] for r in csv.DictReader(open(a.labels, encoding='utf-8'))} if os.path.exists(a.labels) else set()
    atf = {}
    for r in csv.DictReader(open(os.path.join(a.pairs, 'atf_lines.csv'), encoding='utf-8')):
        if r['object'] == 'tablet':
            atf.setdefault(r['p_number'], []).append(r)

    if a.review == 'columns':
        return columns_review(a, seg_dir, sides, atf)
    cands = []
    for r in csv.DictReader(open(os.path.join(a.pairs, 'sides.csv'), encoding='utf-8')):
        if r['p_number'] not in train or r['status'] not in FAILED or r['side_id'] in have or int(r['n_atf']) < 1:
            continue
        s = sides[r['side_id']]
        running = r['atf_scope'] == 'running'
        lines = [x for x in atf.get(r['p_number'], []) if (x['surface'] == '' if running else x['surface'] == r['role'])]
        if not lines or len({x['column'] for x in lines}) > 1:
            continue
        dense = 'hint' in s
        cands.append((not dense, -abs(int(r['n_pred']) - int(r['n_atf'])), r['side_id'], r, s, lines, running))
    cands.sort(key=lambda c: c[:3])
    dense, other = [c for c in cands if not c[0]], [c for c in cands if c[0]]
    cands = [c for pair in zip(dense, other) for c in pair] + dense[len(other):] + other[len(dense):]   # alternate

    write_tasks(a, seg_dir, [(c[2], c[3], c[4], c[5], c[6]) for c in cands[:a.n]], 'lines', train)


def write_tasks(a, seg_dir, chosen, review, train, why=None):
    os.makedirs(os.path.join(a.out, 'img'), exist_ok=True)
    tasks = []
    for sid, r, s, lines, running in chosen:
        img = cv2.imread(os.path.join(seg_dir, s['image']))
        H, W = img.shape[:2]
        rot = int(s.get('rotation_deg') or 0)
        if rot:
            img = cv2.rotate(img, ROTATE[rot])
        cv2.imwrite(os.path.join(a.out, 'img', sid + '.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        pred = []
        for ln in s['lines']:
            (x0, y0), (x1, y1) = turn_points(ln['baseline'], rot, W, H)
            if x1 < x0:
                x0, y0, x1, y1 = x1, y1, x0, y0
            pred.append([round(float(v), 1) for v in (x0, y0, x1, y1)])
        tasks.append(dict(side=sid, tablet=r['p_number'], img=f'img/{sid}.jpg', w=img.shape[1], h=img.shape[0],
                          rotation_deg=rot, role=r['role'], status=r['status'], n_pred=int(r['n_pred']),
                          n_atf=int(r['n_atf']), atf_scope='running' if running else r['role'], dense='hint' in s,
                          atf=[[x['label'], x['text']] for x in lines], lines=pred, review=review,
                          split='train' if r['p_number'] in train else 'test',
                          atf_columns=len({x['column'] for x in lines}), why=(why or {}).get(sid, '')))
    with open(os.path.join(a.out, 'tasks.json'), 'w', encoding='utf-8') as f:
        json.dump(tasks, f, ensure_ascii=False)
    print(f'{len(tasks)} {review} tasks ({sum(t["dense"] for t in tasks)} dense) -> {a.out}/tasks.json')


def columns_review(a, seg_dir, sides, atf):
    """Sides that may be written in columns, round-robin over the kinds of evidence, plus ordinary sides."""
    split = {r['p_number']: r['split'] for r in csv.DictReader(open(a.split, encoding='utf-8'))}
    train = {p for p, v in split.items() if v == 'train'}
    score = {}
    if os.path.exists(a.cols_seg):
        for s in json.load(open(a.cols_seg, encoding='utf-8'))['sides']:
            if s.get('columns'):
                score[s['side_id']] = s['columns']['score']
    kinds = {k: [] for k in ('@column', 'detector', 'pieces', 'ratio', 'ordinary')}
    for r in csv.DictReader(open(os.path.join(a.pairs, 'sides.csv'), encoding='utf-8')):
        s = sides.get(r['side_id'])
        if s is None or r['p_number'] not in split or (len(s['lines']) < 3 and r['p_number'] not in a.include):
            continue
        running = r['atf_scope'] == 'running'
        lines = [x for x in atf.get(r['p_number'], []) if (x['surface'] == '' if running else x['surface'] == r['role'])]
        n_side = int(r['n_atf']) / (2 if running else 1)          # running counts cover both sides
        item = (r['side_id'], r, s, lines, running)
        if r['p_number'] in a.include:
            kinds.setdefault('included', []).append(item)
            continue
        if len({x['column'] for x in lines}) > 1:
            kinds['@column'].append(item)
        elif score.get(r['side_id'], 0) >= 1.5:
            kinds['detector'].append(item)
        elif 'pieces' in r['qa']:
            kinds['pieces'].append(item)
        elif lines and n_side >= 1.6 * int(r['n_pred']):
            kinds['ratio'].append(item)
        else:
            kinds['ordinary'].append(item)
    rnd = random.Random(a.seed)
    for k in kinds:
        rnd.shuffle(kinds[k])
    n_ord = a.n // 5
    pos, i = [], 0
    while len(pos) < a.n - n_ord and any(len(kinds[k]) > i for k in ('@column', 'detector', 'pieces', 'ratio')):
        for k in ('@column', 'detector', 'pieces', 'ratio'):
            if i < len(kinds[k]) and len(pos) < a.n - n_ord:
                pos.append((k, kinds[k][i]))
        i += 1
    chosen = pos + [('ordinary', x) for x in kinds['ordinary'][:n_ord]] + [('included', x) for x in kinds.get('included', [])]
    rnd.shuffle(chosen)                                 # so the ordinary sides are not all at the end
    print('candidates: ' + ', '.join(f'{k} {len(v)}' for k, v in kinds.items()))
    write_tasks(a, seg_dir, [x for _, x in chosen], 'columns', train, why={x[0]: k for k, x in chosen})


if __name__ == '__main__':
    main()
