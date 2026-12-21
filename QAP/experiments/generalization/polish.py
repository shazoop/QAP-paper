"""Finish a slow matrix LASSO using exact coordinate updates and the Phase 1 certificate."""
import numpy as np
from scipy.linalg.blas import daxpy
import torch

from router import certificate, GAP_TOL, KKT_TOL


def polish(v, gq, gh, cross, energy, scale, lam, iterations):
    # v is the standardized optimization variable. Check all coordinates, including
    # zeros outside the working set, with the original double-precision certificate.
    for sweep in range(10000):
        gap, kkt, violation = certificate(v, gq, gh, cross, energy, scale, lam)
        if sweep % 100 == 0:
            print('coordinate refinement', sweep, 'gap', gap, 'kkt', kkt, flush=True)
        if gap <= GAP_TOL and kkt <= KKT_TOL:
            return v, dict(iterations=iterations, refinement_batches=sweep,
                           relative_dual_gap=gap, relative_kkt=kkt)
        selected = torch.topk(violation.flatten(), min(2048, v.numel())).indices
        selected = selected[violation.flatten()[selected] > 0]
        if not len(selected):
            raise RuntimeError(f'Positive dual gap without any violating coordinates: {gap}')
        dest, src = torch.unravel_index(selected, v.shape)
        # The Hessian entry of Q V H is Q[i,k] H[l,j] for coordinates (i,j),(k,l).
        gram = (gq[dest[:, None], dest] * gh[src[:, None], src]).contiguous().cpu().numpy()
        grad = (gq @ v @ gh - cross)[dest, src].cpu().numpy()
        x = v[dest, src].cpu().numpy()
        cost = (lam / scale[src]).cpu().numpy()
        diag = gram.diagonal()
        assert np.all(diag > 0)
        for _ in range(24):
            for j in range(len(x)):
                trial = x[j] - grad[j] / diag[j]
                new = np.copysign(max(0., abs(trial) - cost[j] / diag[j]), trial)
                delta = new - x[j]
                if delta:
                    x[j] = new
                    grad = daxpy(gram[j], grad, a=delta)
            station = np.where(x != 0., abs(grad + cost * np.sign(x)),
                               np.maximum(0., abs(grad) - cost))
            if (station / cost).max() < 1.e-5:
                break
        v[dest, src] = torch.as_tensor(x, device=v.device)
    raise RuntimeError(f'Coordinate refinement failed the full certificate: {gap}, {kkt}')
