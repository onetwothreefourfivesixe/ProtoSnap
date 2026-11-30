"""Compare line models on held-out CDLI tablets by how well their lines agree with the transliterations.

There is no line truth for these photographs, so the measures are agreement with the ATF: on every obverse or reverse
with a single-column ATF surface, the predicted line count against the ATF's (running ATF: obverse + reverse against
the running count), and the lines report/pair_cdli_atf.py pairs. All sides of the held-out tablets count, not only
the easy ones that gave training labels.

    python -m line_segmentation.eval.cdli_pairing_summary --split <pseudo_labels>/split.csv \\
        run6=<pairs of run 6>/sides.csv finetune=<pairs of the new model>/sides.csv
"""
import argparse
import csv
from collections import defaultdict

SCORED = ('matched', 'matched_fragments', 'aligned', 'count_mismatch')


def summarise(sides_csv, tablets):
    rows = [r for r in csv.DictReader(open(sides_csv, encoding='utf-8')) if r['p_number'] in tablets]
    diffs, run = [], defaultdict(lambda: [0, 0])
    for r in rows:
        base = r['status'].replace('_running', '')
        if base not in SCORED:
            continue
        if r['atf_scope'] == 'running':
            run[r['p_number']][0] += int(r['n_pred']); run[r['p_number']][1] = int(r['n_atf'])
        else:
            diffs.append(int(r['n_pred']) - int(r['n_atf']))
    diffs += [p - m for p, m in run.values()]
    n = max(1, len(diffs))
    return dict(units=len(diffs), exact=sum(d == 0 for d in diffs) / n, within1=sum(abs(d) <= 1 for d in diffs) / n,
                mean_abs=sum(abs(d) for d in diffs) / n, under=sum(d < 0 for d in diffs) / n,
                paired=sum(int(r['n_paired']) for r in rows), paired_clean=sum(int(r['n_paired']) for r in rows if not r['qa']))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--split', required=True, help='split.csv of data/truth/cdli_pseudo_labels.py')
    ap.add_argument('--which', default='test')
    ap.add_argument('runs', nargs='+', help='name=path to a pair_cdli_atf.py sides.csv')
    a = ap.parse_args()
    tablets = {r['p_number'] for r in csv.DictReader(open(a.split, encoding='utf-8')) if r['split'] == a.which}
    print(f'{len(tablets)} {a.which} tablets; a unit is an obverse/reverse with its own ATF count, or a running-text tablet')
    print(f'{"run":16s} {"units":>5s} {"exact":>6s} {"within 1":>8s} {"mean |d|":>8s} {"too few":>7s} {"paired":>6s} {"clean":>6s}')
    for spec in a.runs:
        name, path = spec.split('=', 1)
        s = summarise(path, tablets)
        print(f'{name:16s} {s["units"]:5d} {s["exact"]:6.1%} {s["within1"]:8.1%} {s["mean_abs"]:8.2f} {s["under"]:7.1%} '
              f'{s["paired"]:6d} {s["paired_clean"]:6d}')


if __name__ == '__main__':
    main()
