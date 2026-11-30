"""Align predicted lines with transliteration lines when their numbers differ.

Input: the predicted lines of one or more sides (in reading order of sides) and the number m of transliteration lines
they carry. Output: for every predicted line, the transliteration line (0-based) it shows, or None, with a confidence
margin.

1. Fragments: on each side, consecutive lines (top to bottom) closer than half a line spacing that sit side by side
   (horizontal overlap under 30% of the shorter) are one written line split by the model; they are merged and share
   one transliteration line.
2. Alignment by dynamic programming over the merged lines, top to bottom: each line is either kept, with a
   transliteration index increasing down the text, or dropped (a false line). Costs:
     gap        w_gap * |gap / spacing - index step| between consecutive kept lines on the same side: the space
                between two kept lines should be a whole number of line spacings
     skip       skip_cost per transliteration line with no predicted line (missed by the model, or not on the photo)
     drop       drop_cost * (score / median score) * min(1, length / median length) per dropped line: weak, short
                lines are cheap to drop
     side       between sides the gap says nothing; skipped lines there cost side_skip_cost each (lines on an edge)
3. Confidence: with forward and backward passes, the best total cost given each choice for each line (each index,
   or dropped). A line's margin is the cost of its second-best choice minus its best. A line is paired only when its
   best choice is an index and the margin is at least min_margin; a tablet with one line missing at an unknown
   place (an evenly spaced tablet with m - 1 lines) has margin near 0 on every line and stays unpaired.
"""
import math
import re
from statistics import median

INF = float('inf')


def count_signs(text):
    """Approximate number of signs in one ATF text line: syllables, logograms, determinatives and numbers each count
    one; a compound |A+B| counts one; damage and editorial marks are ignored; '...' (gap of unknown length) counts two;
    a normalised word in guillemets (pseudo-ATF) counts one per 2.5 characters."""
    t = re.sub(r'\|[^|]*\|', ' X ', text)                       # compounds
    norm = re.findall(r'«([^»]*)»', t)
    t = re.sub(r'«[^»]*»', ' ', t)
    t = t.replace('...', ' x x ').replace('…', ' x x ')
    t = re.sub(r'\d+\([^)]*\)', ' N ', t)                        # numbers like 3(disz)
    t = re.sub(r'[\[\]#?!*<>⸢⸣_˹˺]', '', t)
    t = re.sub(r'[{}]', ' ', t)                                    # determinatives are signs of their own
    n = len([w for w in re.split(r'[\s.\-:+/]+', t) if w])
    n += sum(max(1, round(len(w.replace(' ', '')) / 2.5)) for w in norm)
    return n


def _geometry(lines):
    """(v, u0, u1, length, score) per line: v the height across the side's mean line direction, u0-u1 the extent along."""
    t = math.radians(sum(l['angle_deg'] for l in lines) / len(lines)) if lines else 0.0
    c, s = math.cos(t), math.sin(t)
    out = []
    for l in lines:
        (x0, y0), (x1, y1) = l['baseline']
        us = sorted((x0 * c + y0 * s, x1 * c + y1 * s))
        v = ((-x0 * s + y0 * c) + (-x1 * s + y1 * c)) / 2
        out.append({'v': v, 'u0': us[0], 'u1': us[1], 'len': us[1] - us[0], 'score': l['score'], 'members': [l]})
    return out


def _spacing(vs):
    d = [b - a for a, b in zip(vs, vs[1:]) if b - a > 0]
    return median(d) if d else None


def merge_fragments(lines, max_dv=0.5, min_overlap=0.3):
    """Merged lines (dicts with v, u0, u1, len, score, members), top to bottom."""
    g = sorted(_geometry(lines), key=lambda x: x['v'])
    if len(g) < 2:
        return g
    sp = _spacing([x['v'] for x in g])
    merged = True
    while merged and len(g) > 1:
        merged = False
        for i in range(len(g) - 1):
            a, b = g[i], g[i + 1]
            ov = min(a['u1'], b['u1']) - max(a['u0'], b['u0'])
            if b['v'] - a['v'] < max_dv * sp and ov < min_overlap * min(a['len'], b['len']):
                w = a['len'] + b['len']
                g[i] = {'v': (a['v'] * a['len'] + b['v'] * b['len']) / max(w, 1e-6), 'u0': min(a['u0'], b['u0']),
                        'u1': max(a['u1'], b['u1']), 'len': w, 'score': max(a['score'], b['score']),
                        'members': a['members'] + b['members']}
                del g[i + 1]
                merged = True
                break
    return g


def align(sides, m, w_gap=2.0, skip_cost=1.2, drop_cost=1.0, side_skip_cost=0.3, max_step=4, max_drops=3,
          min_margin=0.8, diffs=(-1, 0, 1), atf_signs=None, w_len=1.5):
    """sides: list of predicted-line lists (one per side, in reading order). m: transliteration lines.

    Only sides whose merged line count minus m is in `diffs` are aligned. With a difference of 0 the merged lines are
    paired in order (margin reported as inf). Without atf_signs, only a difference of 0 or +1 is reliable: on 591 eBL
    test faces, one missing line was ~60% right. With atf_signs (the default diffs assume them) and the defaults, the
    same faces gave 94.0% precision and 56.6% recall over all transliteration lines (equal counts alone: 94.8%, 45.4%):
    one missing line 136/142 right, one extra 361/395; two missing (15/25) and two extra (5/17) are left out.

    atf_signs (optional): the number of signs in each transliteration line. Each kept line then also costs
    w_len * |log(line length / median length on its side) - log(signs / median signs)| (capped at 1.5): long
    transliteration lines should fall on long predicted lines and short ones on short.

    Returns (assignments, info): assignments maps id(line) -> (index or None, margin, merged_with) for every input line;
    info has the mode ('in_order', 'aligned' or 'skipped'), the total cost, spacing per side and the numbers of kept,
    dropped and skipped lines."""
    seq, spacing = [], []
    for k, lines in enumerate(sides):
        g = merge_fragments(lines)
        sp = _spacing([x['v'] for x in g])
        spacing.append(sp)
        for x in g:
            x['side'] = k
            seq.append(x)
    n = len(seq)
    res = {id(l): (None, 0.0, 1) for lines in sides for l in lines}
    if n == 0 or m == 0 or (n - m) not in diffs:
        return res, {'mode': 'skipped', 'cost': None, 'spacing': spacing, 'kept': 0, 'dropped': n, 'skipped': m}
    if n == m:
        for j, x in enumerate(seq):
            for mem in x['members']:
                res[id(mem)] = (j, INF, len(x['members']))
        return res, {'mode': 'in_order', 'cost': None, 'spacing': spacing, 'kept': n, 'dropped': 0, 'skipped': 0}
    ms = median([x['score'] for x in seq]) or 1.0
    ml = median([x['len'] for x in seq]) or 1.0
    drop = [drop_cost * min(1.5, x['score'] / ms) * min(1.0, x['len'] / ml) for x in seq]
    cum = [0.0]
    for d in drop:
        cum.append(cum[-1] + d)

    N = [[0.0] * m for _ in range(n)]                  # length cost of keeping line l at index j
    if atf_signs and w_len:
        sm = median([max(1, c) for c in atf_signs])
        side_ml = {k: median([x['len'] for x in seq if x['side'] == k]) or 1.0 for k in {x['side'] for x in seq}}
        for l, x in enumerate(seq):
            rl = math.log(max(x['len'], 1e-6) / side_ml[x['side']])
            for j in range(m):
                N[l][j] = w_len * min(1.5, abs(rl - math.log(max(1, atf_signs[j]) / sm)))

    def drops(a, b):                                   # cost of dropping lines a..b-1
        return cum[b] - cum[a] if b > a else 0.0

    def trans(k, l, dj):                               # kept line k, then kept line l (k < l), index step dj >= 1
        a, b = seq[k], seq[l]
        if a['side'] == b['side']:
            sp = spacing[a['side']]
            if not sp:
                return skip_cost * (dj - 1)
            return w_gap * abs((b['v'] - a['v']) / sp - dj) + skip_cost * (dj - 1)
        return side_skip_cost * (dj - 1)

    # forward: F[l][j] best cost of lines 0..l with l kept at index j
    F = [[INF] * m for _ in range(n)]
    for l in range(n):
        for j in range(m):
            best = drops(0, l) + skip_cost * j + N[l][j] if l <= max_drops else INF
            for k in range(max(0, l - max_drops - 1), l):
                dk = drops(k + 1, l)
                for jp in range(max(0, j - max_step), j):
                    if F[k][jp] < INF:
                        c = F[k][jp] + dk + trans(k, l, j - jp) + N[l][j]
                        if c < best:
                            best = c
            F[l][j] = best
    # backward: B[l][j] best cost of lines l+1..n-1 given l kept at index j
    B = [[INF] * m for _ in range(n)]
    for l in range(n - 1, -1, -1):
        for j in range(m):
            best = drops(l + 1, n) + skip_cost * (m - 1 - j) if n - 1 - l <= max_drops else INF
            for r in range(l + 1, min(n, l + max_drops + 2)):
                dr = drops(l + 1, r)
                for jn in range(j + 1, min(m, j + max_step + 1)):
                    if B[r][jn] < INF:
                        c = dr + trans(l, r, jn - j) + N[r][jn] + B[r][jn]
                        if c < best:
                            best = c
            B[l][j] = best
    M = [[F[l][j] + B[l][j] for j in range(m)] for l in range(n)]
    total = min(min(row) for row in M)

    def dropped_cost(l):                               # best total with line l dropped
        best = INF
        for k in range(max(-1, l - max_drops - 1), l):         # previous kept line k (-1: none)
            for r in range(l + 1, min(n, k + max_drops + 2) + 1):  # next kept line r (n: none)
                if r - k - 1 > max_drops:
                    continue
                d = drops(k + 1, r)
                if k == -1 and r == n:
                    best = min(best, d + skip_cost * m)
                elif k == -1:
                    best = min(best, min(d + skip_cost * j + N[r][j] + B[r][j] for j in range(m)))
                elif r == n:
                    best = min(best, min(F[k][j] + d + skip_cost * (m - 1 - j) for j in range(m)))
                else:
                    for j in range(m):
                        if F[k][j] == INF:
                            continue
                        for jn in range(j + 1, min(m, j + max_step + 1)):
                            best = min(best, F[k][j] + d + trans(k, r, jn - j) + N[r][jn] + B[r][jn])
        return best

    kept = 0
    for l, x in enumerate(seq):
        opts = sorted([(M[l][j], j) for j in range(m)] + [(dropped_cost(l), None)], key=lambda o: o[0])
        (c1, j1), (c2, _) = opts[0], opts[1]
        margin = c2 - c1
        idx = j1 if (j1 is not None and margin >= min_margin) else None
        kept += j1 is not None
        for mem in x['members']:
            res[id(mem)] = (idx, round(margin, 3), len(x['members']))
    return res, {'mode': 'aligned', 'cost': round(total, 3), 'spacing': spacing, 'kept': kept, 'dropped': n - kept, 'skipped': m - kept}


def qa_flags(lines, piece_dv=1.0, min_overlap=0.3):
    """Geometric warnings for one side's predicted lines, as a list of strings:
    'crossing'  two baselines intersect (a slanted false line cutting through others)
    'pieces'    two lines within piece_dv line spacings in height sit side by side (overlap under min_overlap of the
                shorter): one written line probably split, beyond what merge_fragments joins
    A side with a flag can have a count that agrees by chance; its pairs need checking."""
    flags = []
    segs = [l['baseline'] for l in lines]

    def cross(p, q):
        (x1, y1), (x2, y2) = p
        (x3, y3), (x4, y4) = q
        d = (x2 - x1) * (y4 - y3) - (y2 - y1) * (x4 - x3)
        if abs(d) < 1e-9:
            return False
        t = ((x3 - x1) * (y4 - y3) - (y3 - y1) * (x4 - x3)) / d
        u = ((x3 - x1) * (y2 - y1) - (y3 - y1) * (x2 - x1)) / d
        return 0 < t < 1 and 0 < u < 1
    if any(cross(segs[i], segs[j]) for i in range(len(segs)) for j in range(i + 1, len(segs))):
        flags.append('crossing')
    g = sorted(_geometry(lines), key=lambda x: x['v'])
    sp = _spacing([x['v'] for x in g])
    if sp:
        for i, a in enumerate(g):
            for b in g[i + 1:]:
                if b['v'] - a['v'] >= piece_dv * sp:
                    break
                if min(a['u1'], b['u1']) - max(a['u0'], b['u0']) < min_overlap * min(a['len'], b['len']):
                    flags.append('pieces')
                    break
            if flags and flags[-1] == 'pieces':
                break
    return flags


def length_agreement(pairs, min_lines=5):
    """Rank correlation between predicted line length and ATF sign count over a side's paired lines, or None with fewer
    than min_lines ATF lines or no spread in sign counts. pairs: [(predicted line, ATF index, signs)]; fragments that
    share an ATF line are summed. The ATF index must be a stable key (e.g. the line's row in the ATF). Real line divisions give a clearly positive value (median +0.47 on eBL test faces
    with model lines paired in order: +0.50); below 0, pairs were right 75-84% of the time against 97% at or above 0
    (run 6), so a negative value means a wrong pairing or an ATF whose lines are not the tablet's lines."""
    import numpy as np
    by = {}
    for ln, j, sg in pairs:
        (x0, y0), (x1, y1) = ln['baseline']
        L, _ = by.get(j, (0.0, sg))
        by[j] = (L + math.hypot(x1 - x0, y1 - y0), sg)
    if len(by) < min_lines:
        return None
    lens, signs = zip(*(by[j] for j in sorted(by)))
    if len(set(signs)) < 2 or len(set(lens)) < 2:
        return None

    def ranks(v):                                      # tied values share their average rank (Spearman), so ties are
        v = np.asarray(v, float); order = np.argsort(v, kind='stable'); r = np.empty(len(v))   # never broken arbitrarily
        r[order] = np.arange(len(v))
        for x in np.unique(v):
            r[v == x] = r[v == x].mean()
        return r
    return float(np.corrcoef(ranks(lens), ranks(signs))[0, 1])

