"""Five-fold cross-validation of the column-divider network against the hand-built heuristic (segment/columns.py).

Each fold model is trained on the other four folds (eBL column faces, eBL tune single-column faces, clean CDLI
single-column sides, plus synthetic columns) and predicts its own fold. The held-out sets (eBL test single-column
faces, CDLI sides whose ATF marks @column) are predicted by the mean of the five fold models.

A side "has columns" when its score (network: highest per-x probability; heuristic: divider score) clears a
threshold. Thresholds are set on the cross-validated negatives to allow 0, 1, 2 or 5% false splits; at each:
  recall     share of eBL column faces detected
  position   of those with usable positions, the share whose strongest divider lies in a true gap (+-3% of the width)
  dividers   share of all true gaps hit by some divider found (the heuristic finds at most one per side)
  extra      dividers found per detected face that hit no gap
  test FS    false splits on the 622 held-out eBL test single-column faces (and on CDLI clean sides in the CV)
The heuristic works from the stored half-resolution grey image, a little coarser than in segment_images.py.

    python -m line_segmentation.columns.cv [--data tablet_data/columns_dataset] [--epochs 40] [--out weights/columns/cv1]
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from line_segmentation.columns.data import STRIDE, ColumnFaces, collate, load_face, load_rows
from line_segmentation.columns.model import DividerNet, loss_fn, peaks
from line_segmentation.segment.columns import divider

TRAIN_SOURCES = ('ebl_columns', 'ebl_single', 'cdli_single')
MIN_SEP = 0.04


def train_fold(root, rows, epochs, dev, seed):
    torch.manual_seed(seed)
    ds = ColumnFaces(root, rows, train=True, seed=seed)
    dl = DataLoader(ds, batch_size=8, shuffle=True, collate_fn=collate, num_workers=0)
    m = DividerNet().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * len(dl))
    for ep in range(epochs):
        m.train(); tot = 0
        for b in dl:
            b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
            loss, _, _ = loss_fn(m(b['gray'], b['maps']), b)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        if (ep + 1) % 10 == 0:
            print(f'  epoch {ep + 1}: loss {tot / len(dl):.3f}', flush=True)
    return m.eval()


@torch.no_grad()
def predict(models, root, rows, dev):
    """Per face: mean per-x probability of the models (stride 4) and the face width in stride-1 px."""
    out = {}
    for r in rows:
        g, maps, _ = load_face(root, r)
        gt = torch.from_numpy(g)[None, None].to(dev); mt = torch.from_numpy(maps)[None].to(dev)
        h, w = maps.shape[1:]
        ph, pw = (-h) % 4, (-w) % 4
        if ph or pw:
            gt = torch.nn.functional.pad(gt, (0, 2 * pw, 0, 2 * ph)); mt = torch.nn.functional.pad(mt, (0, pw, 0, ph))
        p = np.mean([torch.sigmoid(m(gt, mt))[0, :w].cpu().numpy() for m in models], axis=0)
        out[r['face']] = p
    return out


def heuristic(root, rows):
    out = {}
    for r in rows:
        g, maps, _ = load_face(root, r)
        h, w = maps.shape[1:]
        face = cv2.cvtColor((cv2.resize(g, (4 * w, 4 * h)) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        d = divider(face, maps, 1.0)
        out[r['face']] = (d[1], d[0]) if d else (-9.0, None)        # (score, x stride-1)
    return out


def found(r, net, heur, thr):
    """(has columns?, [divider x in stride-1 px], score)."""
    if net is not None:
        p = net[r['face']]
        xs = [i * STRIDE + STRIDE / 2 for i in peaks(p, thr, max(2, int(MIN_SEP * len(p))))]
        return bool(xs), xs, float(p.max())
    s, x = heur[r['face']]
    return s >= thr, ([x] if s >= thr and x is not None else []), s


def report(name, rows_cv, rows_test, rows_cdli_cols, net=None, heur=None):
    scores = lambda rows: np.array([found(r, net, heur, np.inf if net is None else 2.0)[2] for r in rows])
    negs = [r for r in rows_cv if r['n_columns'] == '1']
    poss = [r for r in rows_cv if r['n_columns'] != '1']
    ns = np.sort(scores(negs))[::-1]
    print(f'\n{name}: {len(poss)} column faces, {len(negs)} single-column (CV), {len(rows_test)} eBL test single-column')
    print(f'  {"false splits":>12s} {"thr":>6s} {"recall":>7s} {"position":>9s} {"dividers":>9s} {"extra":>6s} {"test FS":>8s} {"CDLI FS":>8s} {"CDLI @col":>9s}')
    for fs in (0.0, 0.01, 0.02, 0.05):
        k = int(np.floor(fs * len(ns)))
        thr = float(ns[k]) + 1e-6 if k < len(ns) else float(ns[-1])
        det = pos_hit = pos_n = div_hit = div_n = extra = 0
        for r in poss:
            has, xs, _ = found(r, net, heur, thr)
            gaps = json.loads(r['dividers']) if int(r['divider_ok']) else []
            W = int(r['w']); tol = 0.03 * W
            det += has
            if gaps:
                div_n += len(gaps)
                div_hit += sum(any(g[0] - tol <= x <= g[1] + tol for x in xs) for g in gaps)
                if has:
                    pos_n += 1; pos_hit += any(g[0] - tol <= xs[0] <= g[1] + tol for g in gaps)
                    extra += sum(not any(g[0] - tol <= x <= g[1] + tol for g in gaps) for x in xs)
        test_fs = np.mean([found(r, net, heur, thr)[0] for r in rows_test]) if rows_test else float('nan')
        cdli = [r for r in negs if r['source'] == 'cdli_single']
        cdli_fs = np.mean([found(r, net, heur, thr)[0] for r in cdli]) if cdli else float('nan')
        cols = sum(found(r, net, heur, thr)[0] for r in rows_cdli_cols)
        print(f'  {fs:12.0%} {thr:6.2f} {det / len(poss):7.1%} {pos_hit / max(1, pos_n):9.1%} {div_hit / max(1, div_n):9.1%} '
              f'{extra / max(1, pos_n):6.2f} {test_fs:8.1%} {cdli_fs:8.1%} {cols:5d}/{len(rows_cdli_cols)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', default='tablet_data/columns_dataset')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--out', default='weights/columns/cv1')
    ap.add_argument('--skip-heuristic', action='store_true')
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(a.out, exist_ok=True)
    cv_rows = load_rows(a.data, folds=[str(k) for k in range(5)], sources=TRAIN_SOURCES)
    test_rows = load_rows(a.data, folds=['test']); cdli_cols = load_rows(a.data, folds=['cdli_cols'])
    net, models = {}, []
    for k in range(5):
        t0 = time.time()
        tr = [r for r in cv_rows if r['fold'] != str(k)]; te = [r for r in cv_rows if r['fold'] == str(k)]
        print(f'fold {k}: train {len(tr)} ({sum(r["n_columns"] != "1" for r in tr)} with columns), held out {len(te)}', flush=True)
        m = train_fold(a.data, tr, a.epochs, dev, seed=k)
        torch.save(m.state_dict(), os.path.join(a.out, f'fold{k}.pt'))
        net.update(predict([m], a.data, te, dev)); models.append(m)
        print(f'  {time.time() - t0:.0f}s', flush=True)
    net.update(predict(models, a.data, test_rows + cdli_cols, dev))
    np.savez_compressed(os.path.join(a.out, 'cv_probs.npz'), **{k.replace('/', '_'): v for k, v in net.items()})
    report('network (5-fold CV)', cv_rows, test_rows, cdli_cols, net=net)
    if not a.skip_heuristic:
        heur = heuristic(a.data, cv_rows + test_rows + cdli_cols)
        json.dump({k: [float(v[0]), v[1]] for k, v in heur.items()}, open(os.path.join(a.out, 'heuristic.json'), 'w'))
        report('heuristic (segment/columns.py)', cv_rows, test_rows, cdli_cols, heur=heur)


if __name__ == '__main__':
    main()
