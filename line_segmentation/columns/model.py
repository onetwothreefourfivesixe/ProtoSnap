"""Small column-divider network on top of the line model's outputs (about 90k parameters).

grey (stride 2) -> two convs, the second with stride 2 -> joined with the kernel and band maps (stride 4) -> two
dilated convs -> pooled over the written rows of each x (band-weighted mean and max) -> three dilated 1-D convs along
x -> one logit per x: "a column divider runs here". A side has columns when its highest per-x probability clears the
threshold; each further peak above it (at least 4% of the width apart) is a further divider.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def block(cin, cout, stride=1, dil=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, padding=dil, dilation=dil, bias=False),
                         nn.GroupNorm(4, cout), nn.ReLU(inplace=True))


class DividerNet(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.g1 = block(1, 16); self.g2 = block(16, 16, stride=2)
        self.f1 = block(18, c, dil=1); self.f2 = block(c, c, dil=2)
        self.x = nn.Sequential(*[nn.Sequential(nn.Conv1d(2 * c, 2 * c, 5, padding=2 * d, dilation=d, bias=False),
                                               nn.GroupNorm(4, 2 * c), nn.ReLU(inplace=True)) for d in (1, 2, 4)])
        self.head = nn.Conv1d(2 * c, 1, 1)

    def forward(self, gray, maps):
        g = self.g2(self.g1(gray))
        h, w = maps.shape[2:]
        g = g[:, :, :h, :w]
        f = self.f2(self.f1(torch.cat([g, maps], 1)))
        wgt = maps[:, 1:2]                                         # band: where the writing is
        mean = (f * wgt).sum(2) / (wgt.sum(2) + 1e-3)
        mx = (f + (wgt - 1) * 10).amax(2)                          # max over written rows only
        z = self.x(torch.cat([mean, mx], 1))
        return self.head(z)[:, 0]                                  # (n, w) logits


def peaks(prob, thr, min_sep):
    """Indices of local maxima of a 1-D probability array above thr, at least min_sep apart (strongest first)."""
    order = prob.argsort()[::-1]
    out = []
    for i in order:
        if prob[i] < thr:
            break
        if all(abs(int(i) - j) >= min_sep for j in out):
            out.append(int(i))
    return out


def loss_fn(logits, batch):
    """Per-x BCE on faces with usable positions (positives weighted to half the face's loss), plus BCE of the face's
    highest logit against has-columns."""
    tgt, valid, pos_ok = batch['tgt'], batch['valid'], batch['pos_ok']
    l = F.binary_cross_entropy_with_logits(logits, tgt, reduction='none') * valid
    pos = (tgt * valid).sum(1).clamp(min=1); neg = ((1 - tgt) * valid).sum(1).clamp(min=1)
    per = (l * tgt).sum(1) / pos * 0.5 + (l * (1 - tgt)).sum(1) / neg * 0.5
    has = batch['has']
    use = torch.where(has > 0, pos_ok, torch.ones_like(pos_ok))       # negatives: every x is a 0
    x_loss = (per * use).sum() / use.sum().clamp(min=1)
    top = (logits + (valid - 1) * 1e4).amax(1)
    face_loss = F.binary_cross_entropy_with_logits(top, has)
    return x_loss + face_loss, x_loss.item(), face_loss.item()
