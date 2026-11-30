"""Turn the sides marked done in the line editor into training faces for train.py --cdli-faces.

Reads <data>/tasks.json and <data>/marks/<side>.json (written by line_editor/server.py). Each side with status 'done'
and at least one line becomes a face in the format of data/truth/cdli_pseudo_labels.py: <data>/faces.csv plus
<data>/lines/<side>.csv (eBL truth format; lines in reading order; thickness 0.6 x the median line spacing, or 0.45 x
the image height for a single line). The image is the upright view in <data>/img/. Sides of test tablets (the
columns review also offers them) never become training faces.

Column marks (dividers, or 'no columns') of every side, test tablets included, are written to <data>/dividers.csv:
side_id, image, role, split, rotation_deg, w, h (the upright view the marks were drawn on), columns (marked/none),
n_columns, dividers (JSON list of [x0, y0, x1, y1], top first), atf_columns, why.

    python -m line_segmentation.data.truth.line_editor.to_training
    python -m line_segmentation.data.truth.line_editor.to_training --data tablet_data/cdli_priority_located/hand_labels_columns
    python -m line_segmentation.linemodel.train ... --cdli-faces <pseudo_labels>/faces.csv <hand_labels>/faces.csv
"""
import argparse
import csv
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', default='tablet_data/cdli_priority_located/hand_labels')
    ap.add_argument('--tablets', default='tablet_data/cdli_priority_located/line_dataset_hints/tablets.csv',
                    help='for the period in the source name')
    a = ap.parse_args()
    tasks = {t['side']: t for t in json.load(open(os.path.join(a.data, 'tasks.json'), encoding='utf-8'))}
    period = {}
    if os.path.exists(a.tablets):
        period = {t['p_number']: (t['period'] or 'unknown').split(' (')[0] for t in csv.DictReader(open(a.tablets, encoding='utf-8'))}
    os.makedirs(os.path.join(a.data, 'lines'), exist_ok=True)
    rows, n_skip, n_todo = [], 0, 0
    for side, t in tasks.items():
        mp = os.path.join(a.data, 'marks', side + '.json')
        m = json.load(open(mp, encoding='utf-8')) if os.path.exists(mp) else {'status': 'todo'}
        if t.get('split') == 'test':
            continue
        if m['status'] != 'done' or not m.get('lines'):
            n_skip += m['status'] == 'skip'; n_todo += m['status'] != 'skip'
            continue
        ls = sorted(m['lines'], key=lambda l: (l[1] + l[3]) / 2)
        ys = [(l[1] + l[3]) / 2 for l in ls]
        gaps = [b - c for c, b in zip(ys, ys[1:]) if b - c > 0]
        thick = 0.6 * float(np.median(gaps)) if gaps else 0.45 * t['h']
        with open(os.path.join(a.data, 'lines', side + '.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['column', 'line_index', 'line_label', 'ax0', 'ay0', 'ax1', 'ay1', 'thickness'])
            for i, l in enumerate(ls):
                w.writerow(['single', i, '', *[round(v, 1) for v in l], round(thick, 1)])
        rows.append(dict(face=side, tablet=t['tablet'], file=os.path.join(a.data, t['img']),
                         source='cdli-hand-' + period.get(t['tablet'], 'unknown').replace(' ', '_'), n_lines=len(ls),
                         status='hand', rescaled=int(t.get('dense', False)), rotation_deg=t['rotation_deg']))
    # column marks: every side whose columns were decided (dividers drawn, or 'no columns'), whatever its line status
    div_rows = []
    for side, t in tasks.items():
        mp = os.path.join(a.data, 'marks', side + '.json')
        m = json.load(open(mp, encoding='utf-8')) if os.path.exists(mp) else {}
        if m.get('columns') in ('none', 'marked'):
            div_rows.append(dict(side_id=side, image=side.split('__')[0], role=t['role'], split=t.get('split', ''),
                                 rotation_deg=t['rotation_deg'], w=t['w'], h=t['h'], columns=m['columns'],
                                 n_columns=len(m.get('dividers', [])) + 1, dividers=json.dumps(m.get('dividers', [])),
                                 atf_columns=t.get('atf_columns', ''), why=t.get('why', '')))
    if div_rows:
        with open(os.path.join(a.data, 'dividers.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(div_rows[0]))
            w.writeheader()
            w.writerows(div_rows)
        print(f'{len(div_rows)} sides with column marks ({sum(r["columns"] == "marked" for r in div_rows)} with '
              f'dividers) -> {a.data}/dividers.csv (segment_images.py --dividers)')
    with open(os.path.join(a.data, 'faces.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['face', 'tablet', 'file', 'source', 'n_lines', 'status', 'rescaled', 'rotation_deg'])
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} faces done ({sum(r["n_lines"] for r in rows)} lines), {n_skip} skipped, {n_todo} still to do '
          f'-> {a.data}/faces.csv')


if __name__ == '__main__':
    main()
