"""Export the CDLI tablets' line segments paired with their transliteration lines, as one self-contained folder.

Input: a pair_cdli_atf.py output (lines.csv, sides.csv, tablets.csv, atf/), the segment_images.py run it paired
(lines.json, crops/, views/) and the list the transliterations came from. Only tablets that are fully or mostly paired
are exported: at least --min-coverage (0.75) of the transliteration lines of their obverse and reverse (or of their
running text) have a predicted line. Edge lines are not counted, since edges are not segmented. Each line keeps its
pairing method, margin, QA flags and a `clean` column (no QA flag); --clean-only keeps only those lines.

Output (--out): README.md, crops_atf.csv (crop -> row of its line in atf/<P>.atf), tablets.csv, sides.csv, lines.csv, provenance.json, crops/<line_id>.jpg (each line cut
along its own angle, as segment_images wrote it), views/<side_id>.png (the side as segmented, turned as in the
photograph), atf/<P>.atf (each tablet's whole transliteration as supplied), and <out>.zip unless --no-zip.

    python -m line_segmentation.report.export_cdli_lines
    python -m line_segmentation.report.export_cdli_lines --clean-only --out tablet_data/exports/cdli_priority_lines_clean
"""
import argparse
import csv
import datetime
import json
import math
import os
import shutil

from line_segmentation.report.align_lines import count_signs
from line_segmentation.report.atf_unicode import SIGNLIST, add_columns
from line_segmentation.report.pair_cdli_atf import LENGTH_FLAG_BELOW, MAIN_OBJECTS, ROLE_FLAG_MARGIN, parse_atf

ROOT = 'tablet_data/cdli_priority_located'
LIST = 'data/priority_located_no_online_text - priority_located_no_online_text.csv'

README = """# CDLI tablet lines paired with transliterations

{n_lines} text lines from {n_sides} sides of {n_tablets} cuneiform tablets, each a line segment found by the ProtoSnap
line model on a CDLI photograph and paired with one line of the tablet's transliteration. Only tablets that are fully
or mostly paired are included: at least {min_cov:.0%} of the transliteration lines of their obverse and reverse have a
line ({n_full} tablets fully). {n_clean} lines carry no quality warning (`clean`). Exported {date}.

## Where it comes from

- **Tablets**: the first {n_list} tablets (to {until}) of `priority_located_no_online_text.csv`, tablets located in
  printed editions whose text is not online; {n_photo} have a CDLI photograph. The transliterations come from that list
  (column `atf_transliteration`): mostly DRAFT ATF converted from printed editions and not collated with the photographs
  (`atf_status` in tablets.csv says from which edition), some PSEUDO-ATF with normalised words in «».
- **Photographs**: CDLI (<https://cdli.earth/>), downloaded with `line_segmentation/data/ingest/download_cdli_urIII.py`.
- **Lines**: `line_segmentation/segment/segment_images.py` with the default model (`{weights}`), splitting each
  photograph into views (`--views auto`), turning sideways sides (`--orient auto`), and enlarging densely written sides
  from their expected line count (`--hints`), and reading sides whose transliteration marks two columns one column at a
  time (`--columns known`). Only the obverse and reverse are segmented; edges are not.
- **Pairing**: `line_segmentation/report/pair_cdli_atf.py`. A side is paired with the transliteration lines of its
  surface (`@obverse`/`@reverse`), or, for text numbered straight through without surfaces (`*_running`), the obverse
  and reverse together. Pieces of one written line are merged first. Equal counts are paired in reading order
  (`pairing = in_order`); with one line more or one fewer than the transliteration, lines are aligned on line spacing
  and on line length against the transliteration's sign counts, and only lines with a clear margin are paired
  (`pairing = aligned`, `align_margin` >= 0.8).

## How good it is

Measured on 591 eBL test faces where the true pairing is known (one column, every line annotated), with the same
model and settings: 94.0% of paired lines get the right transliteration line (in order 94.8%; aligned with one line
missing 96%, with one extra 91%), and 56.6% of all transliteration lines are paired. Sides without QA flags: 94.8%;
with a geometric flag: 79.4%; with the `length` flag: 75-84%. CDLI photographs and draft transliterations are harder
than eBL's, so expect lower figures here: on these tablets, longer lines go with longer transliteration lines less
clearly than on eBL (median rank correlation lower than eBL's +0.50), and a draft's numbered lines are not
always the tablet's lines (several short entries can share one line). Nothing here was checked by hand line by line.

QA flags (`qa`, per side): `crossing` two predicted lines cross; `pieces` one written line seems split into
side-by-side pieces; `length` over 5 or more paired lines, longer lines go with shorter transliteration lines
(`length_r` < 0); `role` the line lengths fit clearly better with obverse and reverse swapped (which view is the
obverse comes from the photograph's layout); `review` the side's lines were judged wrong when the training labels were
checked by eye.

## Files

- `crops_atf.csv`: the direct link, one row per crop: `crop` (image), `line_id`, `p_number`, `atf_file`, `atf_row`
  (line number in that file, 1-based), `atf_line` (the line exactly as written there, with its number), `atf_label`,
  `atf_surface` (or `(running text)`), `atf_text`, `sign_names`, `atf_unicode`, `unicode_unmapped` (see below),
  `clean`.
- `tablets.csv`: one row per tablet with paired lines: `p_number`, `cdli_url`, `designation`, `museum_no`, `period`,
  `provenience`, `factgrid` (FactGrid item), `atf_status`, `atf_quality` (draft, pseudo, or empty when the list gives
  no status), `atf_lines` (lines of the main object), `atf_lines_sides` (of them on obverse and reverse, or running
  text), `atf_lines_edges` (on edges: never paired, edges are not segmented), `atf_running`, `sides`, `paired_lines`,
  `clean_lines`, `coverage` (share of `atf_lines_sides` paired), `clean_coverage` (the same with clean lines only),
  `photo` (CDLI file name).
- `sides.csv`: one row per segmented side with paired lines: `side_id`, `p_number`, `role` (obverse/reverse, as
  estimated from the photograph's layout), `view` (views/ image), `view_box` (x0, y0, x1, y1 of the view in the CDLI
  photograph), `rotation_deg` (turn applied to read it), `long_side` (input size of the model; 1024 unless enlarged), `columns` (2 where the transliteration marks two
  `@column`s and a divider was found, else 1),
  `n_pred` (lines found), `n_atf` (transliteration lines for the side, or for the whole tablet when running),
  `atf_scope`, `status`, `n_paired`, `length_r`, `qa`.
- `lines.csv`: one row per paired line: `line_id`, `p_number`, `side_id`, `order` (reading order on the side),
  `column` (1, 2 on sides read in columns, else empty),
  `crop`, `polygon` and `baseline` (in the view's pixels), `polygon_photo` and `baseline_photo` (in the CDLI
  photograph's pixels), `angle_deg`, `score` (model confidence, 0-1), `atf_label` (line number in the transliteration),
  `atf_surface`, `atf_text`, `sign_names`, `atf_unicode`, `unicode_unmapped`, `atf_signs` (signs counted in
  `atf_text`), `pairing`, `align_margin`, `fragments` (how many predicted lines share this transliteration line),
  `status`, `qa`, `clean`, `atf_quality`.
- `atf/<p_number>.atf`: the whole transliteration as supplied, with its own line numbers.

Sign names and Unicode (`sign_names`, `atf_unicode`): `atf_text` converted sign by sign
(line_segmentation/report/atf_unicode.py), words kept: names joined by `-` (`|UD×(U.U.U)| ŠE-KIN-TAR`), Unicode signs
of a word written together (`𒌗 𒊺𒆥𒋻`); determinatives are signs; unread signs stay `x` (name `X`), gaps `…`. Values
are looked up in the CDLI value list `OSL_vs_CDLI_signlist - proposed_signlist.csv` first, then in eBL's value-to-sign
table; numerals `n(unit)` become Unicode numeric signs where Unicode has them. A sign that cannot be converted stays in
transliteration in `atf_unicode` and is listed in `unicode_unmapped` ({unicode_rate} of signs converted; most of the
rest are Akkadian words written out whole in the edition, which cannot be split into signs). This is a reading aid
generated from the transliteration, not a collation of the tablet.
- `provenance.json`: model, weights checksum, segmentation and pairing settings, code version.

## Use and licence

The photographs, and so the crops and views, come from CDLI, whose terms allow non-commercial use and do not allow
republishing them without permission of the holding institutions. The transliterations are drafts made from printed
editions (cited in `atf_status`). Keep this set for internal research use; do not publish it as it stands.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--pairs', default=f'{ROOT}/line_dataset_hints')
    ap.add_argument('--seg', default=f'{ROOT}/segment_run6_hints/lines.json')
    ap.add_argument('--list', default=LIST)
    ap.add_argument('--until', default='P588174')
    ap.add_argument('--manifest', default=f'{ROOT}/manifest.csv')
    ap.add_argument('--out', default='tablet_data/exports/cdli_priority_lines')
    ap.add_argument('--min-coverage', type=float, default=0.75, help='share of obverse/reverse ATF lines paired (0 = every tablet)')
    ap.add_argument('--exclude', default='line_segmentation/data/truth/cdli_pseudo_label_exclude.csv',
                    help='sides rejected on review: their lines get the QA flag review')
    ap.add_argument('--clean-only', action='store_true')
    ap.add_argument('--no-zip', action='store_true')
    a = ap.parse_args()

    seg = json.load(open(a.seg, encoding='utf-8'))
    seg_dir = os.path.dirname(os.path.abspath(a.seg))
    segsides = {s['side_id']: s for s in seg['sides']}
    src, n_list = {}, 0
    for r in csv.DictReader(open(a.list, encoding='utf-8')):
        p = r['P_number'].strip()
        if p.startswith('P') and p not in src:
            src[p] = r; n_list += 1
        if p == a.until:
            break
    manifest = {r['p_number']: r for r in csv.DictReader(open(a.manifest, encoding='utf-8'))}
    tabs = {t['p_number']: t for t in csv.DictReader(open(os.path.join(a.pairs, 'tablets.csv'), encoding='utf-8'))}
    sides = {s['side_id']: s for s in csv.DictReader(open(os.path.join(a.pairs, 'sides.csv'), encoding='utf-8'))}
    rejected = {r['face'] for r in csv.DictReader(open(a.exclude, encoding='utf-8'))} if os.path.exists(a.exclude) else set()
    lines = []
    for r in csv.DictReader(open(os.path.join(a.pairs, 'lines.csv'), encoding='utf-8')):
        if r['side_id'] in rejected:
            r['qa'] = ';'.join([f for f in r['qa'].split(';') if f] + ['review'])
        if r['atf_text'] and (not a.clean_only or not r['qa']):
            lines.append(r)
    n_face, n_edge = {}, {}                               # ATF lines of the main object on obverse/reverse (or running), on edges
    for x in csv.DictReader(open(os.path.join(a.pairs, 'atf_lines.csv'), encoding='utf-8')):
        if x['object'] == 'tablet':
            d = n_face if x['surface'] in ('', 'obverse', 'reverse') else n_edge
            d[x['p_number']] = d.get(x['p_number'], 0) + 1
    paired, clean = {}, {}
    for r in lines:
        k = (r['atf_surface'], r['atf_label'], r['atf_text'])          # fragments share one ATF line: count it once
        paired.setdefault(r['p_number'], set()).add(k)
        if not r['qa']:
            clean.setdefault(r['p_number'], set()).add(k)
    coverage = {p: len(v) / n_face[p] for p, v in paired.items() if n_face.get(p)}
    keep = {p for p, c in coverage.items() if c >= a.min_coverage - 1e-9}
    lines = [r for r in lines if r['p_number'] in keep]

    if os.path.exists(a.out):
        shutil.rmtree(a.out)
    for d in ('crops', 'views', 'atf'):
        os.makedirs(os.path.join(a.out, d))

    out_lines = []
    for r in lines:
        s = segsides[r['side_id']]
        ln = next(l for l in s['lines'] if l['order'] == int(r['order']))
        x0, y0 = s['view_box'][:2]
        line_id = f"{r['side_id']}__L{int(r['order']):02d}"
        shutil.copyfile(os.path.join(seg_dir, ln['crop']), os.path.join(a.out, 'crops', line_id + '.jpg'))
        out_lines.append(dict(
            line_id=line_id, p_number=r['p_number'], side_id=r['side_id'], order=r['order'], column=r.get('column', ''),
            crop=f'crops/{line_id}.jpg',
            polygon=json.dumps(ln['polygon']), baseline=json.dumps(ln['baseline']),
            polygon_photo=json.dumps([[round(x + x0, 1), round(y + y0, 1)] for x, y in ln['polygon']]),
            baseline_photo=json.dumps([[round(x + x0, 1), round(y + y0, 1)] for x, y in ln['baseline']]),
            angle_deg=ln['angle_deg'], score=ln['score'], atf_label=r['atf_label'], atf_surface=r['atf_surface'],
            atf_text=r['atf_text'], atf_signs=count_signs(r['atf_text']),
            pairing='in_order' if r['align_margin'] == '' else 'aligned', align_margin=r['align_margin'],
            fragments=r['fragments'], status=r['status'], qa=r['qa'], clean=not r['qa'], atf_quality=r['atf_quality']))

    used_sides = sorted({l['side_id'] for l in out_lines})
    out_sides = []
    for sid in used_sides:
        s, ss = sides[sid], segsides[sid]
        shutil.copyfile(os.path.join(seg_dir, ss['image']), os.path.join(a.out, 'views', sid + '.png'))
        out_sides.append(dict(side_id=sid, p_number=s['p_number'], role=s['role'], view=f'views/{sid}.png',
                              view_box=json.dumps(ss['view_box']), rotation_deg=s['rotation_deg'],
                              long_side=ss.get('long_side', 1024), columns=s.get('columns', 1), n_pred=s['n_pred'], n_atf=s['n_atf'],
                              atf_scope=s['atf_scope'], status=s['status'],
                              n_paired=sum(l['side_id'] == sid for l in out_lines), length_r=s['length_r'],
                              qa=';'.join([f for f in s['qa'].split(';') if f] + (['review'] if sid in rejected else []))))

    out_tabs = []
    for p in sorted({l['p_number'] for l in out_lines}):
        t, r, m = tabs[p], src[p], manifest.get(p, {})
        mine = [l for l in out_lines if l['p_number'] == p]
        shutil.copyfile(os.path.join(a.pairs, 'atf', p + '.atf'), os.path.join(a.out, 'atf', p + '.atf'))
        out_tabs.append(dict(p_number=p, cdli_url=f'https://cdli.earth/{p}', designation=r['designation'],
                             museum_no=r['museum_no'], period=r['period'], provenience=r['provenience'],
                             factgrid=(r.get('FG_Qid') or '').split(':')[-1], atf_status=r['atf_status'],
                             atf_quality=t['atf_quality'], atf_lines=t['atf_lines'], atf_lines_sides=n_face.get(p, 0),
                             atf_lines_edges=n_edge.get(p, 0), atf_running=t['atf_running'],
                             sides=len({l['side_id'] for l in mine}), paired_lines=len(mine),
                             clean_lines=sum(l['clean'] for l in mine), coverage=round(coverage[p], 3),
                             clean_coverage=round(len(clean.get(p, ())) / n_face[p], 3),
                             photo=os.path.basename(m.get('photo', ''))))

    def write(name, rows):
        with open(os.path.join(a.out, name), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    # crop -> its line in atf/<P>.atf: the row of the file and the line exactly as written there
    rows = []
    for p in sorted({l['p_number'] for l in out_lines}):
        text = open(os.path.join(a.out, 'atf', p + '.atf'), encoding='utf-8').read()
        raw = text.splitlines()
        where = {(x['surface'], x['label'], x['text']): x['row'] for x in parse_atf(text) if x['object'] in MAIN_OBJECTS}
        for l in (l for l in out_lines if l['p_number'] == p):
            row = where.get((l['atf_surface'], l['atf_label'], l['atf_text']))
            rows.append(dict(crop=l['crop'], line_id=l['line_id'], p_number=p, atf_file=f'atf/{p}.atf', atf_row=row or '',
                             atf_line=raw[row - 1].strip() if row else '', atf_label=l['atf_label'],
                             atf_surface=l['atf_surface'] or ('(running text)' if l['status'].endswith('_running') else ''),
                             atf_text=l['atf_text'], clean=l['clean']))
    missing = sum(not r['atf_row'] for r in rows)
    if missing:
        print(f'warning: {missing} crops whose ATF line was not found in its atf file')
    write('crops_atf.csv', rows)
    write('tablets.csv', out_tabs)
    write('sides.csv', out_sides)
    write('lines.csv', out_lines)
    uni = [add_columns(os.path.join(a.out, fn)) for fn in ('crops_atf.csv', 'lines.csv')]
    unicode_rate = f'{1 - uni[1][2] / max(1, uni[1][1]):.1%}' if uni[1] else 'n/a'

    def finite(o):
        if isinstance(o, float) and not math.isfinite(o):
            return str(o)
        if isinstance(o, dict):
            return {k: finite(v) for k, v in o.items()}
        if isinstance(o, list):
            return [finite(v) for v in o]
        return o
    prov = dict(exported=datetime.date.today().isoformat(), clean_only=a.clean_only, min_coverage=a.min_coverage,
                segmenter={k: seg['segmenter'][k] for k in ('name', 'version_or_commit')},
                segmentation_settings=finite(seg['settings']), pairs=a.pairs, list=os.path.basename(a.list), until=a.until,
                pairing=dict(aligner='line_segmentation/report/align_lines.align (defaults)',
                             length_flag_below=LENGTH_FLAG_BELOW, role_flag_margin=ROLE_FLAG_MARGIN),
                unicode=dict(converter='line_segmentation/report/atf_unicode.py', signlist=os.path.basename(SIGNLIST),
                             fallback='eBL signs_snippets_metadata value -> sign name', converted=unicode_rate))
    json.dump(prov, open(os.path.join(a.out, 'provenance.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    weights = seg['segmenter']['version_or_commit'].split('weights ')[-1].split(' (')[0]
    with open(os.path.join(a.out, 'README.md'), 'w', encoding='utf-8') as f:
        f.write(README.format(n_lines=len(out_lines), n_sides=len(out_sides), n_tablets=len(out_tabs),
                              n_clean=sum(l['clean'] for l in out_lines), date=prov['exported'], n_list=n_list,
                              min_cov=a.min_coverage, n_full=sum(t['coverage'] >= 1 for t in out_tabs),
                              until=a.until, n_photo=sum(1 for t in tabs.values() if t['photo']), weights=weights,
                              unicode_rate=unicode_rate))
    if not a.no_zip:
        shutil.make_archive(a.out, 'zip', os.path.dirname(a.out), os.path.basename(a.out))
    size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(a.out) for f in fs)
    print(f'{len(out_lines)} lines ({sum(l["clean"] for l in out_lines)} clean), {len(out_sides)} sides, {len(out_tabs)} '
          f'tablets, {size / 1e6:.0f} MB -> {a.out}' + ('' if a.no_zip else f' (+ {a.out}.zip)'))


if __name__ == '__main__':
    main()
