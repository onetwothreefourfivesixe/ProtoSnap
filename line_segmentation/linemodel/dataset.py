"""Phase 7 dataset: which faces train, their truth segments, and augmented training windows.

Index (build_index):
  train  = eBL faces in the Phase 5 TUNE split with coverage >= min_cov (default 0.9)  +  Old Assyrian faces with
           hand labels (status done)  +  with include_heidelberg, the Heidelberg Neo-Assyrian faces in the authors'
           train split that have hand-drawn line annotations and a face crop (eval/evaluate_heidelberg.py writes the
           crops) -- minus a validation slice. The authors' Heidelberg test faces are never included.
  val    = val_frac of the training tablets (by tablet), used for model selection
  test faces are never included; evaluation runs through infer.py + the Phase 5 evaluators.
cdli_items: CDLI faces labelled from transliteration-confirmed predictions (data/truth/cdli_pseudo_labels.py), added
  by train.py --cdli-faces on top of the faces above, with their own tablet split.
Windows: the face is resized so its long side is `long_side` x a random scale in [0.5, 2], a random `win` square is
cut (biased to contain lines), photometric jitter and background polarity swap are applied, and the five target maps
are painted from the transformed segments at stride 4.
"""
from line_segmentation.paths import EBL, OA, DATA_ROOT
import csv, os, random, collections
import numpy as np, cv2, torch
from line_segmentation.linemodel.targets import render_targets, read_segments, oa_segments, polyline_segments, STRIDE


def heidelberg_items(split='train'):
    """Heidelberg faces with hand-drawn lines (data/heidelberg/line_annotations_<split>.csv) whose crop exists in
    <DATA_ROOT>/heidelberg/faces/. Tablet key drops the Vs/Rs side suffix so a tablet's faces stay together."""
    import re
    p = os.path.join('data', 'heidelberg', f'line_annotations_{split}.csv')
    if not os.path.exists(p): return []
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in csv.DictReader(open(p)): by[(r['tablet_CDLI'], r['segm_idx'])][r['line_idx']].append((float(r['x']), float(r['y'])))
    items = []
    for (tab, si), lines in sorted(by.items()):
        f = os.path.join(DATA_ROOT, 'heidelberg', 'faces', f'{tab}__s{si}.jpg')
        if not os.path.exists(f): continue
        segs = polyline_segments([np.array(v) for _, v in sorted(lines.items(), key=lambda kv: int(kv[0]))])
        if segs: items.append(dict(face=f'{tab}__s{si}', tablet='heid-' + re.sub(r'(Vs|Rs)$', '', tab), file=f, source='heid-NA', segments=segs))
    return items


def cdli_items(faces_csvs, val_frac=0.1, seed=0):
    """Line labels written by data/truth/cdli_pseudo_labels.py (faces.csv + lines/<face>.csv in the eBL truth format),
    split by tablet into (train, val) with their own seeded split, so that adding them leaves the other faces' split as
    it was. No height targets (no sign boxes)."""
    items = []
    for faces_csv in ([faces_csvs] if isinstance(faces_csvs, str) else faces_csvs):     # e.g. automatic + hand labels
        root = os.path.dirname(os.path.abspath(faces_csv))
        for f in csv.DictReader(open(faces_csv, encoding='utf-8')):
            lp = os.path.join(root, 'lines', f['face'] + '.csv')
            if os.path.exists(lp) and os.path.exists(f['file']):
                items.append(dict(face=f['face'], tablet=f['tablet'], file=f['file'], source=f['source'], segments=read_segments(lp)))
    tablets = sorted({it['tablet'] for it in items}); random.Random(seed).shuffle(tablets)
    val_t = set(tablets[:max(1, int(round(val_frac * len(tablets))))]) if val_frac > 0 and len(tablets) > 1 else set()
    return [it for it in items if it['tablet'] not in val_t], [it for it in items if it['tablet'] in val_t]


def build_index(min_cov=0.9, val_frac=0.1, seed=0, include_oa=True, include_heidelberg=False, include_heights=False):
    items = []; heights = collections.defaultdict(dict)
    if include_heights:      # eBL lines only: the other sources have no sign boxes (truth/line_heights.py)
        for r in csv.DictReader(open(f'{EBL}/faces/line_heights.csv')):
            if r['valid'] == '1': heights[r['face']][int(r['line_index'])] = (float(r['up']), float(r['down']))
    faces = {f['face']: f for f in csv.DictReader(open(f'{EBL}/faces/faces.csv'))} if os.path.exists(f'{EBL}/faces/faces.csv') else {}
    split = {r['face']: r['split'] for r in csv.DictReader(open(f'{EBL}/split.csv'))} if os.path.exists(f'{EBL}/split.csv') else {}
    for fid, f in faces.items():
        if split.get(fid) != 'tune' or not f['coverage'] or float(f['coverage']) < min_cov: continue
        lp = os.path.join(f'{EBL}/faces/lines', fid + '.csv')
        if not os.path.exists(lp): continue
        items.append(dict(face=fid, tablet=f['tablet'], file=f['file'], source='ebl-' + f['script'], segments=read_segments(lp, heights.get(fid))))
    if include_oa and os.path.exists(f'{OA}/ground_truth/labels.csv'):
        acc = {f['face']: f for f in csv.DictReader(open(f'{OA}/prepared/faces_accepted.csv'))}
        by = collections.defaultdict(list)
        for r in csv.DictReader(open(f'{OA}/ground_truth/labels.csv')):
            if r['status'] == 'done': by[r['face_id']].append(r)
        for fid, rows in by.items():
            f = acc.get(fid)
            if f is None or len(rows) < 1: continue
            im = cv2.imread(f['file'], cv2.IMREAD_GRAYSCALE)
            if im is None: continue
            H, W = im.shape
            items.append(dict(face=fid, tablet=f['p_number'], file=f['file'], source='oa', segments=oa_segments(rows, W, H, float(rows[0]['skew_deg']))))
    if include_heidelberg: items += heidelberg_items('train')
    tablets = sorted({it['tablet'] for it in items}); random.seed(seed); random.shuffle(tablets); nval = max(1, int(val_frac * len(tablets))); val_t = set(tablets[:nval])
    return dict(train=[it for it in items if it['tablet'] not in val_t], val=[it for it in items if it['tablet'] in val_t])


def transform_segments(segs, M):
    out = []
    for s in segs:
        p0 = M @ np.array([s['ax0'], s['ay0'], 1.0]); p1 = M @ np.array([s['ax1'], s['ay1'], 1.0]); sc = np.sqrt(abs(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]))
        q = dict(s, ax0=p0[0], ay0=p0[1], ax1=p1[0], ay1=p1[1], thickness=s['thickness'] * sc)
        if 'up' in s: q['up'], q['down'] = s['up'] * sc, s['down'] * sc
        out.append(q)
    return out


class LineWindows(torch.utils.data.Dataset):
    def __init__(self, items, win=768, long_side=1024, scale=(0.5, 2.0), rot=4.0, per_face=4, aug=True, shrink=0.4, band_frac=0.7, ignore_gap=1.5):
        self.items, self.win, self.long, self.scale, self.rot, self.per_face, self.aug = items, win, long_side, scale, rot, per_face, aug
        self.shrink, self.band_frac, self.ignore_gap = shrink, band_frac, ignore_gap
        self.cache = {}
    def __len__(self): return len(self.items) * self.per_face
    def _img(self, it):
        if it['file'] not in self.cache:
            im = cv2.imread(it['file']); H, W = im.shape[:2]; s = self.long / max(H, W)
            self.cache[it['file']] = (cv2.resize(im, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA), s)
        return self.cache[it['file']]
    def __getitem__(self, i):
        it = self.items[i % len(self.items)]; im, s0 = self._img(it); H, W = im.shape[:2]
        sc = random.uniform(*self.scale) if self.aug else 1.0; ang = random.uniform(-self.rot, self.rot) if self.aug else 0.0
        # affine: scale about the centre of a randomly chosen line (so windows tend to contain text), rotate, then crop
        segs = transform_segments(it['segments'], np.array([[s0, 0, 0], [0, s0, 0]], float))
        if segs and self.aug:
            s = random.choice(segs); cx, cy = (s['ax0'] + s['ax1']) / 2 + random.uniform(-0.3, 0.3) * self.win / sc, (s['ay0'] + s['ay1']) / 2 + random.uniform(-0.3, 0.3) * self.win / sc
        else: cx, cy = W / 2, H / 2
        M = cv2.getRotationMatrix2D((cx, cy), ang, sc); M[:, 2] += np.array([self.win / 2 - cx, self.win / 2 - cy])
        bg = int(np.median(np.concatenate([im[0], im[-1], im[:, 0], im[:, -1]]).mean(axis=0)))
        win = cv2.warpAffine(im, M, (self.win, self.win), flags=cv2.INTER_LINEAR, borderValue=(bg, bg, bg))
        segs = transform_segments(segs, M)
        if self.aug:
            a = random.uniform(0.7, 1.3); b = random.uniform(-30, 30); win = np.clip(win.astype(np.float32) * a + b, 0, 255)
            if random.random() < 0.15: win = 255 - win                       # light-background museums
            if random.random() < 0.3: win = cv2.cvtColor(cv2.cvtColor(win.astype(np.uint8), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32)
            if random.random() < 0.3:
                q = random.randint(40, 90); ok, enc = cv2.imencode('.jpg', win.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q]); win = cv2.imdecode(enc, 1).astype(np.float32)
            win = win.astype(np.uint8)
        T = render_targets(segs, self.win, self.win, STRIDE, shrink=self.shrink, ignore_gap=self.ignore_gap, band_frac=self.band_frac)
        x = torch.from_numpy(cv2.cvtColor(win, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(255)
        return x, torch.from_numpy(T)
