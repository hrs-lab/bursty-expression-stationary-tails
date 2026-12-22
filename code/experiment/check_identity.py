"""Independent numerical checks of the noisy-marker formulas, using a capped chain."""

from pathlib import Path
import sys
import numpy as np
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification"))
from levels import flux

N = 500
n = np.arange(N + 1)
worst = 0
cases = 0
for beta, lam, nu, delta, q in [
    (0.7, 0.7, 0.7, 1.0, 0.7),
    (2.0, 0.3, 1.1, 0.8, 0.3),
    (0.4, 0.9, 0.2, 1.7, 0.56),
]:
    K = np.array([[-lam, lam], [nu, -nu]])
    P = flux([[beta, 0], [0, 0]], K, q, [delta] * 2, N) * q ** n[:, None]
    for theta in [1.0, 0.52]:
        R = binom.pmf(n[:, None], n[None, :], theta) @ P
        mass = R.sum(axis=1)
        mu = n @ mass
        v = (n - mu) ** 2 @ mass
        pi = nu / (lam + nu)
        b = theta / (1 - q)
        b2 = b + 2 * q * b**2
        factor = delta / (lam + nu)
        cov = n @ R[:, 0] - mu * pi
        u = (2 * v - mu) / (4 * mu**2)
        errors = [
            mu - pi * beta * b / delta,
            v - mu * (b2 + b) / (2 * b) - beta * b * cov / delta,
        ]
        assert factor <= (beta / lam) * u + 1e-11
        for s, f in [(1.0, 0.0), (0.88, 0.12), (0.97, 0.82)]:
            positive = R @ [s, f]
            p = positive.sum()
            ycov = n @ positive - mu * p
            errors.append(ycov - factor * (s * mu - n @ positive))
            assert ycov <= beta / lam * u * (mu - n @ positive) + 1e-11
            for m in range(1, 16):
                tcov = positive[m:].sum() - p * mass[m:].sum()
                errors.append(tcov - factor * m * (s * mass[m] - positive[m]))
                assert -1e-12 <= tcov <= (beta / lam) * u * m * (mass[m] - positive[m]) + 1e-11
                cases += 1
        worst = max(worst, np.max(np.abs(errors)))
assert worst < 1e-10
print("Independent-switch cutoff checks:", cases)
print("Maximum absolute moment or unnormalized flux residual:", worst)
