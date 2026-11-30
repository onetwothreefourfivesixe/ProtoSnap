"""Find the divider between two columns of writing on a tablet side.

Some sides are written in columns whose rows are independent: each column has its own rows, at heights that need not
line up. The line model joins such rows across the divider into one line, so a "line" covers an entry of each column.
This module finds the most likely divider; segment_images.py (--columns) then reads each column on its own.

Two cues, scored at every x across the written area (the model's band map > 0.5), as in the face resized for the
model:
  ruling   a ruled vertical divider: the median ridge response (|d2/dx2| of the image smoothed along y) along the best
           near-vertical path (slope within +-0.08) through the written rows, as a z-score against all x
  phase    rows out of step across x: 1 - the correlation of the kernel map's row profiles in narrow windows left and
           right of x (5% of the written width each)
score = ruling / 3 + 4 x phase; the divider is the x with the highest score in the middle 70% of the written width.

On their own the cues are weak (eBL test, 28 two-column faces and 80 single-column ones): a score >= 2 finds 16
dividers, 11 at the right place, with 3 false alarms; >= 3 finds 7 (6 right) with none. segment_images.py therefore
only tries a split where the transliteration expects clearly more lines than were found (--hints), and keeps it only
when reading the columns separately brings the count closer to the transliteration's. That check is only as good as
the hint: on the CDLI priority list (inflated counts; cracks, tile edges and rulers that look like rulings) most kept
splits were wrong, so --columns stays off there.
"""
import cv2
import numpy as np

SLOPES = np.linspace(-0.08, 0.08, 9)


def divider(face, maps, scale, margin=0.15):
    """(x in face pixels, score, ruling z, phase) of the most likely column divider, or None when the side has too
    little writing. maps/scale: predict_face's output for this face."""
    h0, w0 = face.shape[:2]
    g = cv2.cvtColor(cv2.resize(face, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA),
                     cv2.COLOR_BGR2GRAY).astype(np.float32)
    band = cv2.resize(maps[1], (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR) > 0.5
    rows = np.where(band.sum(1) > 0.05 * band.shape[1])[0]
    cols = np.where(band.sum(0) > 0.05 * band.shape[0])[0]
    if len(rows) < 20 or len(cols) < 40:
        return None
    y0, y1, x0, x1 = rows[0], rows[-1], cols[0], cols[-1]
    sm = cv2.GaussianBlur(g, (0, 0), sigmaX=1.2, sigmaY=4)
    ridge = np.abs(cv2.Sobel(sm, cv2.CV_32F, 2, 0, ksize=3))
    ridge = np.minimum(ridge, np.percentile(ridge[band], 99))
    ys = np.arange(y0, y1)
    rul = np.zeros(g.shape[1])
    for k in SLOPES:
        xs_all = (np.arange(x0, x1)[:, None] + k * (ys[None, :] - (y0 + y1) / 2)).astype(int)
        xs_c = np.clip(xs_all, 0, g.shape[1] - 1)
        ok = (xs_all >= 0) & (xs_all < g.shape[1]) & band[ys[None, :], xs_c]
        vals = np.where(ok, ridge[ys[None, :], xs_c], np.nan)
        enough = ok.sum(1) >= 0.5 * len(ys)
        med = np.where(enough, np.nanmedian(np.where(enough[:, None], vals, 0.0), axis=1), 0.0)
        rul[x0:x1] = np.maximum(rul[x0:x1], med)
    seg = rul[x0:x1]
    z = (rul - np.median(seg)) / (seg.std() + 1e-6)
    K = cv2.GaussianBlur(maps[0], (0, 0), sigmaX=0.5, sigmaY=1.0)
    w = max(4, int(0.05 * (x1 - x0) / 4))
    ky0, ky1 = y0 // 4, y1 // 4 + 1
    phase = np.zeros(g.shape[1])
    for x in range(x0, x1):
        k = x // 4
        if k - w < 0 or k + w >= K.shape[1]:
            continue
        L = K[ky0:ky1, k - w:k - 1].mean(1); R = K[ky0:ky1, k + 2:k + w + 1].mean(1)
        if L.std() > 1e-3 and R.std() > 1e-3:
            phase[x] = 1 - np.corrcoef(L, R)[0, 1]
    score = z / 3 + 4 * phase
    W = x1 - x0
    lo, hi = x0 + int(margin * W), x0 + int((1 - margin) * W)
    x = lo + int(np.argmax(score[lo:hi]))
    return x / scale, float(score[x]), float(z[x]), float(phase[x])
