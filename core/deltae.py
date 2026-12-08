"""CIEDE2000 in PyTorch (differentiable), mirroring :func:`core.colorspace.delta_e2000`."""

from __future__ import annotations

import torch

#: Floor for every square root in ΔE00.  At ΔE = 0 (and on the neutral axis,
#: where C = 0) ``sqrt`` and ``hypot`` have an infinite derivative, which turns
#: the gradient into NaN -- fatal for a fitter that routinely has exact matches.
EPS = 1e-30
_EPS_SQRT = EPS ** 0.5          # 1e-15: subtracted back so ΔE(x, x) is exactly 0


def _hypot(x, y):
    return torch.sqrt(x * x + y * y + EPS)


def delta_e2000(lab1, lab2):
    a = lab1 if isinstance(lab1, torch.Tensor) else torch.as_tensor(lab1, dtype=torch.float64)
    b = lab2 if isinstance(lab2, torch.Tensor) else torch.as_tensor(lab2, dtype=torch.float64)
    L1, a1, b1 = a[..., 0], a[..., 1], a[..., 2]
    L2, a2, b2 = b[..., 0], b[..., 1], b[..., 2]

    C1 = _hypot(a1, b1)
    C2 = _hypot(a2, b2)
    Cb = (C1 + C2) / 2.0
    Cb7 = Cb ** 7
    G = 0.5 * (1.0 - torch.sqrt(Cb7 / (Cb7 + 25.0 ** 7) + EPS))
    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = _hypot(a1p, b1)
    C2p = _hypot(a2p, b2)
    h1p = torch.where((b1 == 0) & (a1p == 0), torch.zeros_like(L1),
                      torch.remainder(torch.rad2deg(torch.atan2(b1, a1p)), 360.0))
    h2p = torch.where((b2 == 0) & (a2p == 0), torch.zeros_like(L1),
                      torch.remainder(torch.rad2deg(torch.atan2(b2, a2p)), 360.0))

    dLp = L2 - L1
    dCp = C2p - C1p
    dhp = h2p - h1p
    dhp = torch.where(dhp > 180.0, dhp - 360.0, dhp)
    dhp = torch.where(dhp < -180.0, dhp + 360.0, dhp)
    dhp = torch.where(C1p * C2p == 0, torch.zeros_like(dhp), dhp)
    dHp = 2.0 * torch.sqrt(C1p * C2p + EPS) * torch.sin(torch.deg2rad(dhp / 2.0))

    Lbp = (L1 + L2) / 2.0
    Cbp = (C1p + C2p) / 2.0
    hsum = h1p + h2p
    habs = torch.abs(h1p - h2p)
    hbp = torch.where(C1p * C2p == 0, hsum,
                      torch.where(habs <= 180.0, hsum / 2.0,
                                  torch.where(hsum < 360.0, (hsum + 360.0) / 2.0,
                                              (hsum - 360.0) / 2.0)))

    T = (1.0
         - 0.17 * torch.cos(torch.deg2rad(hbp - 30.0))
         + 0.24 * torch.cos(torch.deg2rad(2.0 * hbp))
         + 0.32 * torch.cos(torch.deg2rad(3.0 * hbp + 6.0))
         - 0.20 * torch.cos(torch.deg2rad(4.0 * hbp - 63.0)))
    dtheta = 30.0 * torch.exp(-((hbp - 275.0) / 25.0) ** 2)
    Cbp7 = Cbp ** 7
    RC = 2.0 * torch.sqrt(Cbp7 / (Cbp7 + 25.0 ** 7) + EPS)
    SL = 1.0 + (0.015 * (Lbp - 50.0) ** 2) / torch.sqrt(20.0 + (Lbp - 50.0) ** 2)
    SC = 1.0 + 0.045 * Cbp
    SH = 1.0 + 0.015 * Cbp * T
    RT = -torch.sin(torch.deg2rad(2.0 * dtheta)) * RC

    tL = dLp / SL
    tC = dCp / SC
    tH = dHp / SH
    return (torch.sqrt(torch.clamp(tL * tL + tC * tC + tH * tH + RT * tC * tH, min=0.0) + EPS)
            - _EPS_SQRT)
