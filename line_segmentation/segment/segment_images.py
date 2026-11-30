"""Run the line model on any set of tablet images and write the lines it finds.

  python -m line_segmentation.segment.segment_images --images <folder> --out <folder> [options]
  python -m line_segmentation.segment.segment_images --list sides.csv --id-col side_id --file-col file --out <folder> [options]

Steps (documented in line_segmentation/segment/README.md):
  1. Preprocess each image (segment/preprocess.py): 8-bit BGR, alpha flattened onto --background, optional CLAHE.
  2. Optionally split a photograph into tablet views (--views auto): each view is saved as its own image under views/ and
     becomes a side, with coordinates in that view image. Each view gets an estimated role (obverse, reverse, edge_top, ...,
     or other for scale bars and label cards, which are saved but never segmented). --edges decides what happens to edges:
     'skip' (default) saves them without lines, and 'segment' runs the model on them like faces. By default the whole image is one side.
  3. Run the line model (--weights, default paths.LINE_WEIGHTS) and its read-out (linemodel/infer.py) with the settings stored
     in the run's config.json.
     With --hints (expected line counts per image and role) a side whose expected line pitch, at the usual input of 1024
     pixels on the long side, falls outside --hint-range is segmented again at the size that puts the pitch at
     --hint-target. By default only dense sides (expected pitch under 50) are enlarged, to an expected pitch of 60; on
     the 23 densest eBL test faces this paired 305 lines correctly and 6 wrongly, against 253 and 34 without. The expected
     pitch (side height / lines) runs about 1.3 times the true pitch, since margins and damage take part of the height.
     The turn is still decided at the usual size.
     With --orient auto the side is also tried turned 90 degrees each way, and the turn with the best mean line score is
     kept if it beats the unturned side by more than --orient-margin; coordinates are mapped back to the unturned image.
  4. Turn each predicted line into a region: the line's band between its neighbours, extended by --extend line spacings and
     moved down by --shift spacings (the calibrated crop rule of make_crops.py), along the line's own angle when that is
     within --max-line-dev degrees of the face's, and running --end-margin spacings past the line's ends.
  5. Write lines.json (one entry per side, every side included even with no lines), summary.csv, and optionally line
     crops (--crops) and overlays (--overlays N).
Coordinates are pixels of the side's image, origin top left: the image as provided, or with --views auto the saved view
image (view_box gives its place in the original). Lines are ordered top to bottom.
Output is the model's raw read-out: no manual corrections, and low-scoring lines are kept with their score.
"""
import argparse
import csv
import datetime
import glob
import hashlib
import json
import os
import subprocess
import time

import cv2
import numpy as np
import torch

from line_segmentation.linemodel.infer import load_model, predict_face, read_lines, tablet_mask_for
from line_segmentation.paths import DATA_ROOT, LINE_WEIGHTS
from line_segmentation.segment.columns import divider
from line_segmentation.segment.preprocess import BACKGROUNDS, find_views, load_image

IMAGE_EXT = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.webp')
ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
READOUT_KEYS = dict(kernel_thr=0.5, band_thr=0.4, min_area=12, max_reach=1.5, max_dev=45.0, merge_dy=0.5, end_thr=0.2, max_ext=3.0)


def readout_settings(weights, overrides):
    """The read-out settings of a training run (its config.json), with command-line overrides."""
    cfg_p = os.path.join(os.path.dirname(weights), 'config.json'); cfg = json.load(open(cfg_p)) if os.path.exists(cfg_p) else {}
    r = {k: cfg.get(k, v) if cfg.get(k) is not None else v for k, v in READOUT_KEYS.items()}
    r.update({k: v for k, v in overrides.items() if v is not None}); return r, cfg


def line_regions(segs, W, H, extend, shift, end_margin, max_line_dev):
    """Predicted segments -> lines ordered top to bottom, each with a region polygon (4 corners, image pixels of the view)."""
    if not segs:
        return []
    ang = float(np.median([np.degrees(np.arctan2(s['ay1'] - s['ay0'], s['ax1'] - s['ax0'])) for s in segs]))
    Mf = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0); bands = []
    for s in segs:                                                     # each band in the face frame rotated by the median angle
        p0, p1 = Mf @ np.array([s['ax0'], s['ay0'], 1.0]), Mf @ np.array([s['ax1'], s['ay1'], 1.0]); c = (p0[1] + p1[1]) / 2
        bands.append(dict(seg=s, c=c, top=c - s['thickness'] / 2, bot=c + s['thickness'] / 2))
    bands.sort(key=lambda b: b['c'])
    cs = [b['c'] for b in bands]; pitch = float(np.median(np.diff(cs))) if len(cs) > 1 else bands[0]['bot'] - bands[0]['top']
    out = []
    for i, b in enumerate(bands):                                      # boundaries: middle of the gap to each neighbour
        prev, nxt = (bands[i - 1] if i else None), (bands[i + 1] if i + 1 < len(bands) else None)
        top = b['top'] if prev is None else ((prev['bot'] + b['top']) / 2 if prev['bot'] < b['top'] else (prev['c'] + b['c']) / 2)
        bot = b['bot'] if nxt is None else ((b['bot'] + nxt['top']) / 2 if b['bot'] < nxt['top'] else (b['c'] + nxt['c']) / 2)
        top, bot = top - extend * pitch + shift * pitch, bot + extend * pitch + shift * pitch
        s = b['seg']; cx, cy = (s['ax0'] + s['ax1']) / 2, (s['ay0'] + s['ay1']) / 2
        sa = float(np.degrees(np.arctan2(s['ay1'] - s['ay0'], s['ax1'] - s['ax0']))); L = float(np.hypot(s['ax1'] - s['ax0'], s['ay1'] - s['ay0']))
        use = sa if abs(((sa - ang) + 90) % 180 - 90) <= max_line_dev else ang
        M = cv2.getRotationMatrix2D((cx, cy), use, 1.0)                # the line frame: rotation about the segment's middle
        x0, x1 = cx - L / 2 - end_margin * pitch, cx + L / 2 + end_margin * pitch
        y0, y1 = cy + (top - b['c']), cy + (bot - b['c'])
        Mi = cv2.invertAffineTransform(M)
        poly = (np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]], float) @ Mi.T)
        out.append(dict(seg=s, poly=poly, angle=use, frame=(M, x0, y0, x1, y1), pitch=pitch))
    return out


def unrotate(pts, rot, W, H):
    """Points (N, 2) in a face rotated by rot degrees clockwise (cv2.rotate) -> the unrotated face of size W x H."""
    pts = np.asarray(pts, float)
    if rot == 90:
        return np.stack([pts[:, 1], H - pts[:, 0]], axis=1)
    if rot == 270:
        return np.stack([W - pts[:, 1], pts[:, 0]], axis=1)
    return pts


def segment_face(model, face, dev, ro, long_side=1024):
    maps, s = predict_face(model, face, dev, long_side)
    tab = tablet_mask_for(face, maps.shape, s)
    return read_lines(maps, s, ro['kernel_thr'], ro['band_thr'], int(ro['min_area']), ro['max_reach'], ro['max_dev'], ro['merge_dy'], ro['end_thr'], ro['max_ext'], tab)


def mean_score(segs):
    return float(np.mean([g['score'] for g in segs])) if segs else 0.0


def git_version():
    try:
        h = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--', 'line_segmentation'], capture_output=True, text=True).stdout.strip()
        return h + (' with uncommitted changes in line_segmentation/' if dirty else '')
    except Exception:
        return 'unknown'


def training_tablets(weights, faces_csv):
    """Tablets (and their faces) the weights were trained or validated on, from linemodel/list_training_faces.py's table."""
    cfg_p = os.path.join(os.path.dirname(weights), 'config.json')
    if not os.path.exists(faces_csv) or not os.path.exists(cfg_p):
        return None
    rows = list(csv.DictReader(open(faces_csv, encoding='utf-8')))
    col = os.path.basename(os.path.dirname(os.path.abspath(weights)))       # one column per run
    if rows and col not in rows[0]:
        return None
    rows = [r for r in rows if r.get(col)]
    tabs = {}
    for r in rows:
        t = tabs.setdefault(r['tablet'], dict(tablet=r['tablet'], p_number=r['p_number'], source=r['source'], script=r['script'], faces=[]))
        t['faces'].append(dict(face=r['face'], role=r[col]))
    return sorted(tabs.values(), key=lambda t: (t['source'], t['tablet']))


def read_hints(path):
    """({(image id, role): expected lines}, {(image id, role): columns}) from a CSV with columns image, role, lines and
    optionally columns. role is a view role (obverse, reverse, ...), 'whole' (or empty) for --views whole, or
    'obverse+reverse' for a line count that runs over both."""
    hints, cols = {}, {}
    for r in csv.DictReader(open(path, encoding='utf-8')):
        if (r.get('lines') or '').strip():
            k = (r['image'], (r.get('role') or 'whole').strip())
            hints[k] = int(float(r['lines']))
            cols[k] = int(float(r.get('columns') or 1))
    return hints, cols


def hinted_long_sides(views, hints, sid, lo, hi, target, max_long, hint_cols=None):
    """{view index: (long side, hint lines, implied pitch at 1024)} for views whose hinted line pitch at the model's usual
    input size (1024 on the long side) is outside [lo, hi]; such a view is run at the size that puts the pitch at target.
    views: dicts with role, skipped and work (the face as it will be segmented, turned if a turn was kept)."""
    out = {}
    hint_cols = hint_cols or {}
    def size(v):
        h, w = v['work'].shape[:2]
        return h, max(h, w)
    for i, v in enumerate(views):
        if v['skipped']:
            continue
        n = hints.get((sid, v['role']))
        if n:
            h, L = size(v)
            pitch_src = h * hint_cols.get((sid, v['role']), 1) / n        # rows per column set the pitch
        else:
            n = hints.get((sid, 'obverse+reverse'))
            pair = [u for u in views if u['role'] in ('obverse', 'reverse') and not u['skipped']]
            if not n or v['role'] not in ('obverse', 'reverse') or not pair:
                continue
            pitch_src = sum(size(u)[0] for u in pair) * hint_cols.get((sid, 'obverse+reverse'), 1) / n   # one pitch over both sides
            h, L = size(v)
        p = pitch_src * 1024 / L
        if not lo <= p <= hi:
            out[i] = (int(np.clip(1024 * target / p, 384, max_long)), n, round(p, 1))
    return out


def expected_lines(views, i, hints, sid):
    """Expected number of lines on views[i] from the hints: its own role's count, or its share (by height) of an
    obverse+reverse count. None when there is no hint for it."""
    v = views[i]
    n = hints.get((sid, v['role']))
    if n:
        return n
    n = hints.get((sid, 'obverse+reverse'))
    pair = [u for u in views if u['role'] in ('obverse', 'reverse') and not u['skipped']]
    if not n or v['role'] not in ('obverse', 'reverse') or not pair:
        return None
    return n * v['work'].shape[0] / sum(u['work'].shape[0] for u in pair)


def try_columns(model, dev, readout, v, n_exp, mode, ratio, min_score, known_cols=1, known_score=0.5):
    """Split a side at its most likely column divider and read each column on its own. Returns (columns, info):
    columns is a list of segment lists in the side's (turned) pixels, left to right, or None when the side stays whole.
    With mode 'hinted' a split is tried only when the hint expects at least `ratio` times the lines found, and kept
    only when the columns' total is closer to the hint."""
    n0 = len(v['segs'])
    if mode == 'known' and known_cols != 2:
        return None, None
    if known_cols == 2:                     # the transliteration says two columns: always look, with a lower bar
        min_score = min(min_score, known_score)
    elif n0 < 2 or known_cols > 2 or (mode == 'hinted' and (not n_exp or n_exp < ratio * n0)):
        return None, None
    work = v['work']
    maps, sc = predict_face(model, work, dev)
    d = divider(work, maps, sc)
    if d is None:
        return None, None
    x, score, z, phase = d
    info = dict(x=round(x, 1), score=round(score, 2), ruling_z=round(z, 2), phase=round(phase, 2), kept=False)
    if score < min_score:
        info['why'] = 'score'
        return None, info
    pad = max(2, int(0.01 * work.shape[1])); xl, xr = int(x) + pad, max(0, int(x) - pad)
    left = segment_face(model, work[:, :xl], dev, readout)
    right = [dict(sg, ax0=sg['ax0'] + xr, ax1=sg['ax1'] + xr) for sg in segment_face(model, work[:, xr:], dev, readout)]
    info.update(n_whole=n0, n_columns=[len(left), len(right)])
    if len(left) < 2 or len(right) < 2:
        info['why'] = 'a column with fewer than 2 lines'
        return None, info
    if mode == 'hinted' and known_cols != 2 and abs(len(left) + len(right) - n_exp) >= abs(n0 - n_exp):
        info['why'] = 'not closer to the hint'
        return None, info
    info['kept'] = True
    return [left, right], info


def read_dividers(path):
    """{side_id: (state, [[x0, y0, x1, y1], ...], (w, h))} from line_editor/to_training.py's dividers.csv."""
    out = {}
    for r in csv.DictReader(open(path, encoding='utf-8')):
        out[r['side_id']] = (r['columns'], json.loads(r['dividers'] or '[]'), (int(float(r['w'])), int(float(r['h']))))
    return out


def split_marked(model, dev, readout, work, dividers):
    """Read each column between hand-marked dividers on its own: the side is copied with everything outside the column
    blacked out, so coordinates stay those of the side and slanted dividers need no straightening. Returns one segment
    list per column, left to right."""
    H, W = work.shape[:2]
    def x_at(d, y):                                     # a divider extended over the whole height
        x0, y0, x1, y1 = d
        return x0 + (x1 - x0) * (y - y0) / ((y1 - y0) or 1)
    ds = sorted(dividers, key=lambda d: (d[0] + d[2]) / 2)
    bounds = [None] + ds + [None]
    cols = []
    for left, right in zip(bounds, bounds[1:]):
        poly = np.array([[x_at(left, 0) if left else 0, 0], [x_at(right, 0) if right else W, 0],
                         [x_at(right, H) if right else W, H], [x_at(left, H) if left else 0, H]], np.int32)
        mask = np.zeros((H, W), np.uint8); cv2.fillPoly(mask, [poly], 1)
        segs = segment_face(model, np.where(mask[..., None] == 1, work, 0).astype(work.dtype), dev, readout)
        keep = []
        for sg in segs:
            xm, ym = (sg['ax0'] + sg['ax1']) / 2, (sg['ay0'] + sg['ay1']) / 2
            if mask[int(min(H - 1, max(0, ym))), int(min(W - 1, max(0, xm)))]:
                keep.append(sg)
        cols.append(keep)
    return cols


def inputs(a):
    if a.list:
        root = a.root or os.path.dirname(os.path.abspath(a.list))
        return [(r[a.id_col], os.path.join(root, r[a.file_col])) for r in csv.DictReader(open(a.list, encoding='utf-8'))]
    files = sorted(f for f in glob.glob(os.path.join(a.images, '**', '*'), recursive=True) if f.lower().endswith(IMAGE_EXT))
    return [(os.path.splitext(os.path.relpath(f, a.images))[0].replace(os.sep, '__'), f) for f in files]


def main():
    ap = argparse.ArgumentParser(description='Run the line model on a set of tablet images.')
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--images', help='folder of images (searched recursively); the side id is the path without extension')
    src.add_argument('--list', help='CSV listing the images; see --id-col, --file-col and --root')
    ap.add_argument('--id-col', default='side_id'); ap.add_argument('--file-col', default='file'); ap.add_argument('--root', default=None, help='folder that --file-col paths are relative to (default: the CSV\'s folder)')
    ap.add_argument('--out', required=True); ap.add_argument('--weights', default=LINE_WEIGHTS)
    ap.add_argument('--views', choices=['whole', 'auto'], default='whole', help='auto splits photographs that show several tablet views and saves each as views/<side>__v<k>.png')
    ap.add_argument('--edges', choices=['skip', 'segment'], default='skip', help='with --views auto: what to do with views labelled as edges')
    ap.add_argument('--background', choices=sorted(BACKGROUNDS), default='black'); ap.add_argument('--clahe', action='store_true'); ap.add_argument('--exif', action='store_true')
    ap.add_argument('--extend', type=float, default=0.2); ap.add_argument('--shift', type=float, default=0.06); ap.add_argument('--end-margin', type=float, default=0.5)
    ap.add_argument('--max-line-dev', type=float, default=20.0)
    ap.add_argument('--orient', choices=['none', 'auto'], default='none', help='auto also runs the model on each side turned 90 degrees either way and keeps the turn with the highest mean line score')
    ap.add_argument('--orient-margin', type=float, default=0.03, help='with --orient auto: a turn is kept only if its mean score beats the unturned one by more than this')
    for k in READOUT_KEYS: ap.add_argument('--' + k.replace('_', '-'), type=float, default=None, help=f'read-out override (default: the run\'s config.json, else {READOUT_KEYS[k]})')
    ap.add_argument('--hints', help="CSV of expected line counts (columns image, role, lines; role 'whole', a view role, or "
                    "'obverse+reverse'); a side whose expected line pitch at the usual input size is outside --hint-range is "
                    "segmented again at the size that puts it at --hint-target")
    ap.add_argument('--hint-range', type=float, nargs=2, default=(50.0, float('inf')), metavar=('LO', 'HI'),
                    help='expected line pitch (side height / hinted lines, in pixels at 1024 on the long side) that needs no '
                         'rescaling. By default only dense sides are enlarged: on eBL test faces, shrinking sparse sides '
                         'did not pair more lines correctly')
    ap.add_argument('--hint-target', type=float, default=60.0,
                    help='expected line pitch to rescale to; 60 was best of 50-130 on the 23 densest eBL test faces')
    ap.add_argument('--hint-max-long', type=int, default=4096, help='largest long side a rescaled side is run at')
    ap.add_argument('--columns', choices=['none', 'known', 'hinted', 'auto'], default='none',
                    help="split sides written in independent columns and read each column on its own (segment/columns.py). "
                         "'known': only sides whose hint says two columns (hints.csv columns = 2), divider score >= "
                         "--col-score-known; 'hinted': also where --hints expects at least --col-ratio times the lines found, kept only if the "
                         "count gets closer to the hint; 'auto': wherever the divider score reaches --col-score")
    ap.add_argument('--dividers', help="line_editor dividers.csv: sides whose columns were marked by hand are split at the "
                    "marked dividers (or never, when marked as having no columns), before and whatever --columns does")
    ap.add_argument('--col-ratio', type=float, default=1.4)
    ap.add_argument('--col-score-hinted', type=float, default=1.5)
    ap.add_argument('--col-score', type=float, default=3.0)
    ap.add_argument('--col-score-known', type=float, default=0.5, help='divider score needed where the hint says the side has two columns')
    ap.add_argument('--crops', action='store_true', help='also write one image per line, cut along the line');ap.add_argument('--overlays', type=int, default=0, help='draw the lines on the first N images')
    ap.add_argument('--training-faces', default=os.path.join(DATA_ROOT, 'line_model_training_faces.csv'), help='linemodel/list_training_faces.py output, for trained_on')
    ap.add_argument('--name', default='ProtoSnap line model (U-Net, ResNet-34 encoder)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    readout, cfg = readout_settings(a.weights, {k: getattr(a, k) for k in READOUT_KEYS})
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; model = load_model(a.weights, dev)
    items = inputs(a); sides, summary = [], []
    hints, hint_cols = read_hints(a.hints) if a.hints else ({}, {})
    dividers = read_dividers(a.dividers) if a.dividers else {}
    if a.crops: os.makedirs(os.path.join(a.out, 'crops'), exist_ok=True)
    if a.overlays: os.makedirs(os.path.join(a.out, 'overlays'), exist_ok=True)
    if a.views == 'auto': os.makedirs(os.path.join(a.out, 'views'), exist_ok=True)
    t_all = time.time()
    for k, (sid, path) in enumerate(items, 1):
        if not os.path.exists(path):
            sides.append(dict(side_id=sid, error='file not found', lines=[])); summary.append(dict(side_id=sid, view='', n_lines=0, mean_score='', seconds=0, notes='file not found')); continue
        t0 = time.time(); img, notes = load_image(path, a.background, a.exif, a.clahe); H, W = img.shape[:2]
        # pass 1: every view at the model's usual size, with its turn decided
        vs = []
        for v in find_views(img, a.views):
            x0, y0, x1, y1 = v['box']; face = img[y0:y1, x0:x1]
            role = v.get('role', 'whole'); edge = role.startswith('edge'); skipped = role == 'other' or (edge and a.edges == 'skip')
            rot, gap, segs = 0, None, []
            if not skipped:
                segs = segment_face(model, face, dev, readout)
                if a.orient == 'auto':                                  # try the side turned both ways; keep a turn only if clearly better
                    turned = {r: segment_face(model, cv2.rotate(face, ROTATIONS[r]), dev, readout) for r in ROTATIONS}
                    best = max(turned, key=lambda r: mean_score(turned[r])); gap = mean_score(turned[best]) - mean_score(segs)
                    if gap > a.orient_margin: rot, segs = best, turned[best]
            vs.append(dict(v=v, face=face, role=role, skipped=skipped, rot=rot, gap=gap, segs=segs,
                           work=face if rot == 0 else cv2.rotate(face, ROTATIONS[rot])))
        # pass 2 (--hints): views whose expected line pitch is out of range are segmented again at a better size
        rescale = hinted_long_sides(vs, hints, sid, a.hint_range[0], a.hint_range[1], a.hint_target, a.hint_max_long, hint_cols) if hints else {}
        for i, (ls, n_hint, p_hint) in rescale.items():
            while True:
                try:
                    vs[i]['segs'] = segment_face(model, vs[i]['work'], dev, readout, ls); vs[i]['long_side'] = ls; break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if ls <= 1536: break
                    ls = int(ls * 0.75)
            vs[i]['hint'] = dict(lines=n_hint, pitch_at_1024=p_hint)
        # pass 3 (--dividers, --columns): sides written in columns with independent rows are read one column at a time
        if a.columns != 'none' or dividers:
            for i, vv in enumerate(vs):
                if vv['skipped']:
                    continue
                vid_i = sid if vv['v']['id'] == 'whole' else f"{sid}__{vv['v']['id']}"
                if vid_i in dividers:                   # marked by hand: split there, or never
                    state, ds, (mw, mh) = dividers[vid_i]
                    if (mw, mh) != (vv['work'].shape[1], vv['work'].shape[0]):
                        print(f'{vid_i}: divider marks were drawn on a {mw}x{mh} view, this one is '
                              f'{vv["work"].shape[1]}x{vv["work"].shape[0]}; marks not used', flush=True)
                    elif state == 'none':
                        vv['col_info'] = dict(source='hand', kept=False, why='marked as having no columns')
                        continue
                    elif ds:
                        vv['cols'] = split_marked(model, dev, readout, vv['work'], ds)
                        vv['col_info'] = dict(source='hand', kept=True, dividers=ds, n_columns=[len(c) for c in vv['cols']])
                        continue
                if a.columns == 'none':
                    continue
                n_exp = expected_lines(vs, i, hints, sid) if hints else None
                kc = hint_cols.get((sid, vv['role']), 1)
                cols, info = try_columns(model, dev, readout, vv, n_exp, a.columns, a.col_ratio,
                                         a.col_score if a.columns == 'auto' else a.col_score_hinted, kc, a.col_score_known)
                if info:
                    vv['col_info'] = info
                if cols:
                    vv['cols'] = cols
        for s in vs:
            v, face, role, skipped, rot, gap, segs, work = (s[k] for k in ('v', 'face', 'role', 'skipped', 'rot', 'gap', 'segs', 'work'))
            x0, y0, x1, y1 = v['box']; whole = v['id'] == 'whole'; vid = sid if whole else f"{sid}__{v['id']}"
            if not whole:                                               # each view becomes an image of its own, and coordinates refer to it
                vfile = f'views/{vid}.png'; cv2.imwrite(os.path.join(a.out, vfile), face); ox, oy, IW, IH = 0, 0, face.shape[1], face.shape[0]
            else:
                ox, oy, IW, IH = x0, y0, W, H
            FW, FH = face.shape[1], face.shape[0]
            if s.get('cols'):                                          # one column after another; the reverse reads right to left
                order = range(len(s['cols']))[::-1] if role == 'reverse' else range(len(s['cols']))
                regs = []
                for k, ci in enumerate(order, 1):
                    for r in line_regions(s['cols'][ci], work.shape[1], work.shape[0], a.extend, a.shift, a.end_margin, a.max_line_dev):
                        r['column'] = k; regs.append(r)
            else:
                regs = line_regions(segs, work.shape[1], work.shape[0], a.extend, a.shift, a.end_margin, a.max_line_dev)
            lines = []
            for i, r in enumerate(regs, 1):
                sg = r['seg']; poly = unrotate(r['poly'], rot, FW, FH) + [ox, oy]
                b0, b1 = unrotate([[sg['ax0'], sg['ay0']], [sg['ax1'], sg['ay1']]], rot, FW, FH) + [ox, oy]
                ang = (float(r['angle']) + {0: 0, 90: -90, 270: 90}[rot] + 180) % 360 - 180
                bb = [max(0.0, poly[:, 0].min()), max(0.0, poly[:, 1].min()), min(float(IW), poly[:, 0].max()), min(float(IH), poly[:, 1].max())]
                ln = dict(order=i, polygon=[[round(float(px), 1), round(float(py), 1)] for px, py in poly], bbox=[round(float(c), 1) for c in bb],
                          score=round(float(sg['score']), 4), baseline=[[round(float(b0[0]), 1), round(float(b0[1]), 1)], [round(float(b1[0]), 1), round(float(b1[1]), 1)]],
                          angle_deg=round(ang, 2))
                if 'column' in r:
                    ln['column'] = r['column']
                if a.crops:
                    M, cx0, cy0, cx1, cy1 = r['frame']; lf = cv2.warpAffine(work, M, (work.shape[1], work.shape[0]), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
                    c = lf[int(max(0, cy0)):int(min(work.shape[0], cy1)), int(max(0, cx0)):int(min(work.shape[1], cx1))]
                    if c.size: fn = f'{vid}__L{i:02d}.jpg'; cv2.imwrite(os.path.join(a.out, 'crops', fn), c, [cv2.IMWRITE_JPEG_QUALITY, 92]); ln['crop'] = f'crops/{fn}'
                lines.append(ln)
            entry = dict(side_id=vid, width=IW, height=IH, lines=lines)
            if a.orient == 'auto' and not skipped: entry.update(rotation_deg=rot, orient_gap=round(gap, 3))
            if 'hint' in s: entry.update(long_side=s.get('long_side', 1024), hint=s['hint'])
            if 'col_info' in s: entry['columns'] = dict(s['col_info'], n=len(s['cols']) if s.get('cols') else 1)
            if not whole:
                entry.update(image=vfile, role=role, source_image=sid, source_file=path, view_box=[x0, y0, x1, y1])
                if skipped: entry['skipped'] = 'not a tablet view (scale bar, label)' if role == 'other' else 'edge (see --edges)'
            sides.append(entry)
            summary.append(dict(side_id=vid, view=v['id'], role=role, skipped=bool(skipped), rotation=rot if a.orient == 'auto' else '', orient_gap=round(gap, 3) if gap is not None else '',
                                long_side=s.get('long_side', 1024), hint_lines=s.get('hint', {}).get('lines', ''), n_lines=len(lines), mean_score=round(float(np.mean([l['score'] for l in lines])), 3) if lines else '',
                                seconds=round(time.time() - t0, 2), notes='; '.join(notes)))
            if a.overlays and k <= a.overlays:
                vis = (img if whole else face).copy(); lw = max(2, int(max(IW, IH) / 600))
                for ln in lines:
                    cv2.polylines(vis, [np.round(np.array(ln['polygon'])).astype(np.int32)], True, (0, 200, 255), lw)
                    (bx0, by0), (bx1, by1) = ln['baseline']; cv2.line(vis, (int(bx0), int(by0)), (int(bx1), int(by1)), (0, 0, 255), lw)
                    cv2.putText(vis, f"{ln['order']} {ln['score']:.2f}", (int(ln['bbox'][0]) + 4, int(ln['bbox'][1]) + 6 * lw), cv2.FONT_HERSHEY_SIMPLEX, 0.25 * lw, (255, 80, 0), max(1, lw // 2))
                cv2.imwrite(os.path.join(a.out, 'overlays', f'{vid}.jpg'), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if k % 25 == 0 or k == len(items): print(f'{k}/{len(items)} images, {sum(len(s["lines"]) for s in sides)} lines', flush=True)
    sha = hashlib.sha256(open(a.weights, 'rb').read()).hexdigest()[:16]
    trained = training_tablets(a.weights, a.training_faces)
    result = dict(segmenter=dict(name=a.name, version_or_commit=f'{git_version()}; weights {a.weights} (sha256 {sha}...)',
                                 trained_on=[t['tablet'] for t in trained] if trained is not None else 'unknown: run linemodel/list_training_faces.py',
                                 trained_on_detail=trained, training_split_seed=cfg.get('seed'),
                                 tuning=('Training used the faces in trained_on (train and val roles; val picked the checkpoint). The read-out thresholds were '
                                         'set by hand, and the region rule (--extend, --shift) was calibrated on eBL faces of the line model\'s tune and test '
                                         'splits (docs/line_segmentation/line_model.md, Appendix A.8 and A.9). No other data was used.')),
                  settings=dict(views=a.views, edges=a.edges if a.views == 'auto' else None, background=a.background, clahe=a.clahe, exif=a.exif, long_side=1024, columns=dict(mode=a.columns, ratio=a.col_ratio, score_hinted=a.col_score_hinted, score=a.col_score) if a.columns != 'none' else None, hints=dict(file=a.hints, range=list(a.hint_range), target=a.hint_target, max_long=a.hint_max_long) if a.hints else None, readout=readout, extend=a.extend, shift=a.shift,
                                end_margin=a.end_margin, max_line_dev=a.max_line_dev, orient=a.orient, orient_margin=a.orient_margin if a.orient == 'auto' else None),
                  created=datetime.datetime.now().isoformat(timespec='seconds'), sides=sides)
    json.dump(result, open(os.path.join(a.out, 'lines.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    with open(os.path.join(a.out, 'summary.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)
    print(f"{len(items)} images, {len(sides)} sides, {sum(len(s['lines']) for s in sides)} lines, {sum(1 for s in sides if not s['lines'])} sides with none, "
          f"{time.time() - t_all:.0f} s -> {a.out}/lines.json")


if __name__ == '__main__':
    main()
