"""Line finding on eBL faces written in columns, against the eBL truth (whose lines carry their column).

Each truth line (pieces of one column and line index joined) is matched one to one: a predicted line matches it when
it passes through the truth line's middle (x within the predicted line's extent) within 0.35 x the face's line pitch,
each predicted line matching at most one truth line (closest first). A line drawn across two columns can therefore
match only one of their entries. Reported: recall, precision, predicted against truth count, and, for runs with
--columns, the sides split and the divider's distance from the truth boundary (as a share of the written width).

    python -m line_segmentation.eval.evaluate_columns_ebl --seg run6=<lines.json> cols=<lines.json> [--min-cov 0.9]
"""
import argparse
import csv
import json
from collections import defaultdict

import numpy as np

from line_segmentation.paths import EBL


def truth(face):
    by = defaultdict(list)
    for r in csv.DictReader(open(f'{EBL}/faces/lines/{face}.csv')):
        by[(r['column'], r['line_index'])].append([float(r[k]) for k in ('ax0', 'ay0', 'ax1', 'ay1')])
    out = []
    for (col, _), v in by.items():
        v = np.array(v)
        out.append(dict(col=col, x=float(((v[:, 0] + v[:, 2]) / 2).mean()), y=float(((v[:, 1] + v[:, 3]) / 2).mean()),
                        x0=float(v[:, [0, 2]].min()), x1=float(v[:, [0, 2]].max())))
    return out


def boundary(t):
    cols = defaultdict(list)
    for x in t:
        cols[x['col']].append(x)
    c = sorted(cols.values(), key=lambda v: np.median([x['x'] for x in v]))
    if len(c) < 2:
        return None
    return (np.median([x['x1'] for x in c[0]]) + np.median([x['x0'] for x in c[1]])) / 2


def score(sides, faces, min_cov):
    c = defaultdict(float)
    for s in sides:
        f = faces.get(s['side_id'])
        if f is None or f['n_columns'] in ('1', '', '0') or not f['coverage'] or float(f['coverage']) < min_cov:
            continue
        t = truth(s['side_id']); pitch = float(f['pitch_px'] or 50)
        cand = []
        for i, l in enumerate(s['lines']):
            (x0, y0), (x1, y1) = l['baseline']
            lo, hi = min(x0, x1), max(x0, x1)
            for j, tt in enumerate(t):
                if lo <= tt['x'] <= hi:
                    yy = y0 + (y1 - y0) * (tt['x'] - x0) / ((x1 - x0) or 1)
                    d = abs(yy - tt['y'])
                    if d < 0.35 * pitch:
                        cand.append((d, i, j))
        used_p, used_t = set(), set()
        for d, i, j in sorted(cand):
            if i not in used_p and j not in used_t:
                used_p.add(i); used_t.add(j)
        c['faces'] += 1; c['truth'] += len(t); c['pred'] += len(s['lines']); c['hit'] += len(used_t)
        c['abs_count'] += abs(len(s['lines']) - len(t))
        col = s.get('columns')
        if col and col.get('kept'):
            c['split'] += 1
            b = boundary(t)
            if b is not None:
                xs = [x['x0'] for x in t] + [x['x1'] for x in t]
                c['div_err'] += abs(col['x'] - b) / (max(xs) - min(xs)); c['div_n'] += 1
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--seg', nargs='+', required=True, help='name=lines.json')
    ap.add_argument('--min-cov', type=float, default=0.9, help='faces with at least this share of their lines annotated')
    a = ap.parse_args()
    faces = {r['face']: r for r in csv.DictReader(open(f'{EBL}/faces/faces.csv'))}
    print(f'{"run":14s} faces  truth  pred  recall precision mean|count err|  split  divider err')
    for spec in a.seg:
        name, path = spec.split('=', 1)
        c = score(json.load(open(path, encoding='utf-8'))['sides'], faces, a.min_cov)
        de = f'{c["div_err"] / c["div_n"]:.2f}' if c['div_n'] else '-'
        print(f'{name:14s} {int(c["faces"]):5d} {int(c["truth"]):6d} {int(c["pred"]):5d}  {c["hit"] / max(1, c["truth"]):6.1%} '
              f'{c["hit"] / max(1, c["pred"]):9.1%} {c["abs_count"] / max(1, c["faces"]):16.1f} {int(c["split"]):6d}  {de}')


if __name__ == '__main__':
    main()
