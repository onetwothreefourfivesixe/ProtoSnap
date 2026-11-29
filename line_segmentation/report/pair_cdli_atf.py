"""Pair the line model's lines on CDLI photographs with transliterations supplied in a CSV, as a line dataset.

The transliterations come from the list (column --atf-col), not from CDLI: the list is of tablets whose text is not
online. The lines come from segment_images.py run with --views auto on the downloaded photographs (lines.json).

A side is paired with the ATF lines of the matching surface of the tablet's first object (@tablet or @object). Seal
impressions (@seal) and later objects (@envelope) are left out. Pairing is align_lines.align: fragments of one written
line (side by side at one height) are merged first; then equal counts are paired in reading order, and sides with
one line more or up to two lines fewer than the ATF are aligned on line spacing and line length (long ATF lines, by
count_signs, on long predicted lines), pairing only lines with a clear margin. On eBL test faces (with --hints
segmentation) this pairs 57% of transliteration lines correctly at 94% precision, against 45% at 95% for equal counts
alone. Rules, as the `status` of each side:

  matched            the ATF has @obverse/@reverse and the counts agree; paired line by line
  matched_fragments  as matched, after merging fragments of one written line (all fragments get the line's text)
  aligned            one predicted line more, or one or two fewer, than the ATF; lines with alignment margin >= 0.8
                     paired, others not
  *_running          the same, for ATF that numbers its lines straight through without @obverse/@reverse (e.g. the
                     CUSAS 9 drafts): the obverse and reverse are aligned as one sequence (labelled edges such as a
                     trailing @left not counted), with a free break between them. Weaker: lines written on the bottom
                     edge, between the obverse and reverse, are not in the photo's two sides
  count_mismatch     the counts differ otherwise; nothing paired
  ambiguous_views    running ATF but the photo gave several obverse or reverse views; nothing paired
  multi_column       the surface has more than one @column; nothing paired (columns are not ordered top to bottom)
  partial_atf        the ATF gives only some lines (atf_status starts PARTIAL or says partial); nothing paired
  no_atf             no transliteration in the list
  no_surface         the ATF has surfaces but none matching this side's role

sides.csv and lines.csv give geometric warnings in qa (align_lines.qa_flags): 'crossing' when two baselines
intersect and 'pieces' when one written line seems split beyond what the fragment merge joins. A flagged side can
agree in count by chance, so its pairs need checking; an empty qa is the cleaner subset.

lines.csv gives each line's align_margin (empty when paired in order) and fragments (how many predicted lines share
its ATF line).

Edges are not segmented by default (--edges skip), so ATF lines on edges are never paired; they are listed in
atf_lines.csv with the rest.

Output (--out):
  atf/<P>.atf       the transliteration as given in the list
  atf_lines.csv     every ATF text line: p_number, object, surface, column, label, text
  sides.csv         one row per segmented side: counts, status
  lines.csv         one row per predicted line, with its ATF line when paired
  tablets.csv       one row per tablet in the list

    python -m line_segmentation.report.pair_cdli_atf --list <list.csv> --until P588174 --hints-out <download>/hints.csv
    python -m line_segmentation.report.pair_cdli_atf --list <list.csv> --until P588174 \\
        --seg <segment output>/lines.json --manifest <download>/manifest.csv --out <dataset folder>
"""
import argparse
import csv
import json
import os
import re
from collections import defaultdict

from line_segmentation.report.align_lines import INF, align, count_signs, qa_flags

SURFACES = {'obverse', 'reverse', 'left', 'right', 'top', 'bottom', 'edge', 'surface', 'face'}
MAIN_OBJECTS = {'tablet'}                     # parse_atf names the first object 'tablet', whatever it is
TEXT_LINE = re.compile(r"^([0-9][0-9a-zA-Z'′.]*?)\.\s+(.*)$")


def parse_atf(atf):
    """Text lines of an ATF string as dicts: object, surface, column, label, text. surface is '' before any surface."""
    out, obj, cur, surf, col, n_obj = [], 'tablet', 'tablet', '', '', 0
    for raw in atf.splitlines():
        l = raw.strip()
        if not l or l[0] in '&#$>':
            continue
        if l.startswith('@'):
            word, _, rest = l[1:].partition(' ')
            word = word.lower()
            if word in ('tablet', 'object', 'envelope', 'seal', 'bulla', 'prism', 'barrel', 'cone', 'fragment'):
                if word == 'seal':                    # a seal impression sits on the current surface
                    obj = 'seal'
                    continue
                n_obj += 1                            # the first object is the main one; later ones keep their name
                obj = cur = 'tablet' if n_obj == 1 else f'{word}{n_obj}'
                surf, col = '', ''
            elif word in SURFACES:
                obj = cur                             # a new surface ends any seal impression
                surf = word if word not in ('surface', 'face', 'edge') else (word + (' ' + rest if rest else ''))
                col = ''
            elif word == 'column':
                col = rest.strip()
            continue
        m = TEXT_LINE.match(l)
        if m:
            out.append({'object': obj, 'surface': surf, 'column': col, 'label': m.group(1), 'text': m.group(2).strip()})
    return out


def atf_quality(status):
    s = (status or '').upper()
    if 'PARTIAL' in s:
        return 'partial'
    if s.startswith('PSEUDO'):
        return 'pseudo'
    if s.startswith('DRAFT'):
        return 'draft'
    return 'unknown' if s else ''


def surfaces(atf):
    """(lines of the main object by surface, running) for an ATF string; running when the text is numbered straight
    through with no @obverse/@reverse."""
    by_surf = defaultdict(list)
    for x in parse_atf(atf):
        if x['object'] in MAIN_OBJECTS:
            by_surf[x['surface']].append(x)
    return by_surf, bool(by_surf.get('')) and not ({'obverse', 'reverse'} & set(by_surf))


def write_hints(tablets, a, path):
    """Expected line counts for segment_images.py --hints: per single-column @obverse/@reverse, or obverse+reverse for
    running text. Partial transliterations give no hint."""
    rows = []
    for r in tablets:
        atf = (r.get(a.atf_col) or '').strip()
        if not atf or atf_quality(r.get(a.status_col)) == 'partial':
            continue
        p = r[a.id_col].strip()
        by_surf, running = surfaces(atf)
        if running:
            if len({x['column'] for x in by_surf['']}) > 1:
                continue
            rows.append({'image': p, 'role': 'obverse+reverse', 'lines': len(by_surf[''])})
            continue
        for role in ('obverse', 'reverse'):
            lines = by_surf.get(role, [])
            if lines and len({x['column'] for x in lines}) == 1:
                rows.append({'image': p, 'role': role, 'lines': len(lines)})
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['image', 'role', 'lines'])
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} hints for {len({r["image"] for r in rows})} tablets -> {path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--list', required=True)
    ap.add_argument('--id-col', default='P_number')
    ap.add_argument('--atf-col', default='atf_transliteration')
    ap.add_argument('--status-col', default='atf_status')
    ap.add_argument('--until', help='last P-number of the list to include (inclusive)')
    ap.add_argument('--seg', help='lines.json from segment_images.py --views auto')
    ap.add_argument('--manifest', help='manifest.csv of the download, for the photo column')
    ap.add_argument('--out')
    ap.add_argument('--hints-out', help='only write the expected line counts per photo and role, for segment_images.py --hints')
    a = ap.parse_args()

    tablets, seen = [], set()
    with open(a.list, encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            p = (r.get(a.id_col) or '').strip()
            if p.startswith('P') and p not in seen:
                seen.add(p)
                tablets.append(r)
            if a.until and p == a.until:
                break
    if a.hints_out:
        write_hints(tablets, a, a.hints_out)
        return
    if not (a.seg and a.out):
        ap.error('--seg and --out are needed unless --hints-out is given')
    photos = {}
    if a.manifest:
        with open(a.manifest, encoding='utf-8', newline='') as f:
            photos = {r['p_number']: r['photo'] for r in csv.DictReader(f)}
    seg = json.load(open(a.seg, encoding='utf-8'))
    seg_dir = os.path.dirname(a.seg)
    sides_by_p = defaultdict(list)
    for s in seg['sides']:
        sides_by_p[s.get('source_image') or s['side_id'].split('__')[0]].append(s)

    os.makedirs(os.path.join(a.out, 'atf'), exist_ok=True)
    atf_rows, side_rows, line_rows, tab_rows = [], [], [], []
    for r in tablets:
        p, atf = r[a.id_col].strip(), (r.get(a.atf_col) or '').strip()
        quality = atf_quality(r.get(a.status_col))
        if atf:
            with open(os.path.join(a.out, 'atf', f'{p}.atf'), 'w', encoding='utf-8') as f:
                f.write(atf + '\n')
        parsed = parse_atf(atf) if atf else []
        for x in parsed:
            atf_rows.append({'p_number': p, **x})
        main_lines = [x for x in parsed if x['object'] in MAIN_OBJECTS]
        # running text: lines before any surface and no @obverse/@reverse; edge lines after it (e.g. @left) are left out
        by_surf, running = surfaces(atf) if atf else (defaultdict(list), False)

        sides = [s for s in sides_by_p.get(p, []) if not s.get('skipped') and s.get('role') in ('obverse', 'reverse')]
        n_pred = {s['side_id']: len(s['lines']) for s in sides}
        status = {}                                   # side_id -> (status, n_atf)
        line_atf = {}                                 # id(predicted line) -> (ATF line, margin, merged_with)

        def run_align(group, atf_lines, suffix=''):
            res, info = align([s['lines'] for s in group], len(atf_lines),
                              atf_signs=[count_signs(x['text']) for x in atf_lines])
            st = {'in_order': 'matched', 'aligned': 'aligned', 'skipped': 'count_mismatch'}[info['mode']]
            if st == 'matched' and any(v[2] > 1 for v in res.values()):
                st = 'matched_fragments'
            for s in group:
                status[s['side_id']] = (st + suffix, len(atf_lines))
                for ln in s['lines']:
                    idx, margin, k = res[id(ln)]
                    if idx is not None:
                        line_atf[id(ln)] = (atf_lines[idx], margin, k)

        if not atf:
            status = {s['side_id']: ('no_atf', 0) for s in sides}
        elif quality == 'partial':
            status = {s['side_id']: ('partial_atf', len(by_surf.get(s['role'], []))) for s in sides}
        elif running and len({x['column'] for x in by_surf['']}) > 1:
            status = {s['side_id']: ('multi_column', len(by_surf[''])) for s in sides}
        elif running:
            obv = [s for s in sides if s['role'] == 'obverse']
            rev = [s for s in sides if s['role'] == 'reverse']
            if len(obv) == 1 and len(rev) <= 1:
                run_align(obv + rev, by_surf[''], '_running')
            else:
                status = {s['side_id']: ('ambiguous_views', len(by_surf[''])) for s in sides}
        else:
            for s in sides:
                lines = by_surf.get(s['role'], [])
                if not lines:
                    status[s['side_id']] = ('no_surface', 0)
                elif len({x['column'] for x in lines}) > 1:
                    status[s['side_id']] = ('multi_column', len(lines))
                else:
                    run_align([s], lines)

        for s in sides:
            st, n_atf = status[s['side_id']]
            side_rows.append({'p_number': p, 'side_id': s['side_id'], 'role': s['role'], 'image': s.get('image', ''),
                              'rotation_deg': s.get('rotation_deg', 0), 'n_pred': n_pred[s['side_id']],
                              'n_atf': n_atf, 'atf_scope': 'running' if running else s['role'], 'status': st,
                              'n_paired': sum(id(ln) in line_atf for ln in s['lines']), 'atf_quality': quality,
                              'qa': ';'.join(qa_flags(s['lines']))})
            for ln in s['lines']:
                x, margin, k = line_atf.get(id(ln), (None, '', ''))
                line_rows.append({'p_number': p, 'side_id': s['side_id'], 'role': s['role'], 'order': ln['order'],
                                  'crop': ln.get('crop', ''), 'score': ln['score'], 'angle_deg': ln['angle_deg'],
                                  'bbox': json.dumps(ln['bbox']), 'polygon': json.dumps(ln['polygon']),
                                  'status': st, 'atf_quality': quality, 'qa': side_rows[-1]['qa'],
                                  'align_margin': '' if margin in ('', INF) else margin, 'fragments': k,
                                  'atf_surface': x['surface'] if x else '', 'atf_column': x['column'] if x else '',
                                  'atf_label': x['label'] if x else '', 'atf_text': x['text'] if x else ''})
        tab_rows.append({'p_number': p, 'designation': r.get('designation', ''), 'period': r.get('period', ''),
                         'photo': photos.get(p, ''), 'atf_quality': quality, 'atf_lines': len(main_lines),
                         'atf_running': running, 'has_envelope_or_seal': any(x['object'] not in MAIN_OBJECTS for x in parsed),
                         'sides_segmented': len(sides), 'pred_lines': sum(n_pred.values()),
                         'paired_lines': len({id(v[0]) for v in line_atf.values()}),
                         'statuses': ';'.join(sorted({v[0] for v in status.values()}))})

    def write(name, rows, fields=None):
        with open(os.path.join(a.out, name), 'w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    write('atf_lines.csv', atf_rows, ['p_number', 'object', 'surface', 'column', 'label', 'text'])
    write('sides.csv', side_rows)
    write('lines.csv', line_rows)
    write('tablets.csv', tab_rows)
    with open(os.path.join(a.out, 'source.json'), 'w', encoding='utf-8') as f:
        json.dump({'list': a.list, 'until': a.until, 'seg': a.seg, 'seg_dir': seg_dir,
                   'segmenter': seg.get('segmenter', {}).get('version_or_commit'), 'settings': seg.get('settings')},
                  f, ensure_ascii=False, indent=1)

    from collections import Counter
    c = Counter(r['status'] for r in side_rows)
    print(f'{len(tab_rows)} tablets, {sum(1 for t in tab_rows if t["photo"])} with photo, '
          f'{sum(1 for t in tab_rows if t["atf_lines"])} with ATF; {len(side_rows)} sides: ' +
          ', '.join(f'{k} {v}' for k, v in c.most_common()))
    print(f'{sum(1 for l in line_rows if l["atf_text"])} of {len(line_rows)} predicted lines paired with ATF -> {a.out}')


if __name__ == '__main__':
    main()
