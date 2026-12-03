"""Faces of the column-divider set (data/truth/columns_dataset.py) as network inputs and per-x targets.

Input, at stride 4 of the face resized to 1024 px on its long side (the line model's map resolution):
  gray     (1, 2h, 2w)  the stored half-resolution grey image (stride 2), scaled to [0, 1]
  maps     (2, h, w)    run6 kernel and band maps
Target per x (stride 4): 1 inside a divider's gap (widened by one position each side), 0 elsewhere; `has` = the face
has columns; `pos_ok` = the divider positions are usable (otherwise only `has` is trained).

Augmentation (training): horizontal flip, scale 0.8-1.25, grey contrast/brightness, and synthetic columns: a
single-column face cut at a random x in the middle of its writing, the right part moved up or down by 0.35-0.65 of
the line pitch, so its rows no longer continue those on the left (no ruling: that cue only comes from real faces).
"""
import csv
import json
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

STRIDE = 4


def load_rows(root, folds=None, sources=None):
    rows = list(csv.DictReader(open(os.path.join(root, 'faces.csv'), encoding='utf-8')))
    if folds is not None:
        rows = [r for r in rows if r['fold'] in folds]
    if sources is not None:
        rows = [r for r in rows if r['source'] in sources]
    return rows


def load_face(root, row):
    z = np.load(os.path.join(root, 'npz', row['face'] + '.npz'))
    k = z['kernel'].astype(np.float32) / 255; b = z['band'].astype(np.float32) / 255
    g = z['gray'].astype(np.float32) / 255
    h, w = k.shape
    g = cv2.resize(g, (2 * w, 2 * h), interpolation=cv2.INTER_AREA)       # align: stride 2 = exactly 2x the maps
    divs = [d for d in json.loads(row['dividers'])] if int(row['divider_ok']) else []
    return g, np.stack([k, b]), divs


def pitch_of(kernel):
    """Line pitch (stride-4 px) from the autocorrelation of the kernel map's row profile; 10 if unclear."""
    p = kernel.mean(1) - kernel.mean()
    if len(p) < 16:
        return 10.0
    ac = np.correlate(p, p, 'full')[len(p) - 1:]
    lo, hi = 4, min(len(ac) - 1, 60)
    if hi <= lo:
        return 10.0
    return float(lo + np.argmax(ac[lo:hi]))


def written_x(band, thr=0.5):
    cols = np.where((band > thr).sum(0) > 0.05 * band.shape[0])[0]
    return (int(cols[0]), int(cols[-1])) if len(cols) > 10 else None


def synth_columns(g, maps, rng):
    """Cut a single-column face and shift the right part vertically: returns g, maps, [gap] or None."""
    wx = written_x(maps[1])
    if wx is None:
        return None
    x0, x1 = wx
    xs = int(x0 + rng.uniform(0.3, 0.7) * (x1 - x0))
    dy = int(round(rng.choice([-1, 1]) * rng.uniform(0.35, 0.65) * pitch_of(maps[0])))
    if dy == 0:
        return None
    maps = maps.copy(); g = g.copy()
    maps[:, :, xs:] = np.roll(maps[:, :, xs:], dy, axis=1)
    g[:, 2 * xs:] = np.roll(g[:, 2 * xs:], 2 * dy, axis=0)
    return g, maps, [[(xs - 1) * STRIDE, (xs + 1) * STRIDE, 0, maps.shape[1] * STRIDE]]


class ColumnFaces(Dataset):
    def __init__(self, root, rows, train=False, p_synth=0.3, seed=0):
        self.root, self.rows, self.train, self.p_synth = root, rows, train, p_synth
        self.rng = random.Random(seed)
        self.cache = {}

    def __len__(self):
        return len(self.rows)

    def get(self, i):
        if i not in self.cache:
            self.cache[i] = load_face(self.root, self.rows[i])
        return self.cache[i]

    def __getitem__(self, i):
        r = self.rows[i]; g, maps, divs = self.get(i)
        has = int(r['n_columns']) > 1; pos_ok = has and bool(divs)
        synth = 0
        if self.train:
            rng = self.rng
            if not has and rng.random() < self.p_synth:
                out = synth_columns(g, maps, rng)
                if out is not None:
                    g, maps, divs = out; has = pos_ok = True; synth = 1
            if rng.random() < 0.5:
                W = maps.shape[2] * STRIDE
                g = g[:, ::-1].copy(); maps = maps[:, :, ::-1].copy()
                divs = [[W - d[1], W - d[0], d[2], d[3]] for d in divs]
            s = rng.uniform(0.8, 1.25)
            h, w = maps.shape[1:]
            nh, nw = max(8, int(round(h * s))), max(8, int(round(w * s)))
            maps = np.stack([cv2.resize(m, (nw, nh), interpolation=cv2.INTER_LINEAR) for m in maps])
            g = cv2.resize(g, (2 * nw, 2 * nh), interpolation=cv2.INTER_LINEAR)
            sx = nw / w
            divs = [[d[0] * sx, d[1] * sx, d[2] * nh / h, d[3] * nh / h] for d in divs]
            g = np.clip((g - 0.5) * rng.uniform(0.7, 1.4) + 0.5 + rng.uniform(-0.15, 0.15), 0, 1)
        w = maps.shape[2]
        tgt = np.zeros(w, np.float32)
        for xl, xr, _, _ in divs:
            a = max(0, int(np.floor(xl / STRIDE)) - 1); b = min(w, int(np.ceil(xr / STRIDE)) + 2)
            tgt[a:b] = 1
        return dict(gray=torch.from_numpy(np.ascontiguousarray(g))[None], maps=torch.from_numpy(np.ascontiguousarray(maps)),
                    tgt=torch.from_numpy(tgt), has=float(has), pos_ok=float(pos_ok), synth=synth, idx=i)


def collate(batch):
    H = max(b['maps'].shape[1] for b in batch); W = max(b['maps'].shape[2] for b in batch)
    H, W = H + (-H) % 4, W + (-W) % 4
    n = len(batch)
    gray = torch.zeros(n, 1, 2 * H, 2 * W); maps = torch.zeros(n, 2, H, W)
    tgt = torch.zeros(n, W); valid = torch.zeros(n, W)
    for j, b in enumerate(batch):
        h, w = b['maps'].shape[1:]
        gray[j, :, :2 * h, :2 * w] = b['gray']; maps[j, :, :h, :w] = b['maps']
        tgt[j, :w] = b['tgt']; valid[j, :w] = 1
    return dict(gray=gray, maps=maps, tgt=tgt, valid=valid, has=torch.tensor([b['has'] for b in batch]),
                pos_ok=torch.tensor([b['pos_ok'] for b in batch]), synth=torch.tensor([b['synth'] for b in batch]),
                idx=[b['idx'] for b in batch])
