"""Fisher trust-region step with one hard cost and local soft barriers.

Use L L.T = F and y = L.T x / sqrt(2 delta). In these coordinates the
feasible set is the unit ball intersected with a half-space. All relevant
directions lie in the span of g, b and the K barrier normals. A reduced
epigraph problem has at most 2K+2 variables, independent of actor size.
"""
import math

import numpy as np
import torch
from scipy.linalg import cholesky, qr, solve_triangular
from scipy.optimize import minimize


def _support(u, normal, bound):
    """Argmax u.y over ||y||<=1, normal.y<=bound for a unit normal."""
    if bound <= -1:
        return -normal
    length = np.linalg.norm(u)
    if length == 0:
        return min(0., bound) * normal
    v = u / length
    if normal @ v <= bound:
        return v
    t = v - (normal @ v) * normal
    t -= (normal @ t) * normal
    n = np.linalg.norm(t)
    center = bound * normal
    return center if n < 1e-14 else center + math.sqrt(1-bound**2) * (t/n)


def _project(v, normal, bound):
    """Remove solver roundoff without scaling a required cost reduction away."""
    y = v / max(1., np.linalg.norm(v))
    if normal @ y <= bound:
        return y
    t = v - (normal @ v) * normal
    t -= (normal @ t) * normal
    return bound * normal + t * min(1., math.sqrt(1-bound**2)/max(np.linalg.norm(t), 1e-30))


def _reduced(g, normal, bound, A, offsets, weights):
    """Solve epigraph form and use bounded hinge multipliers for a dual bound."""
    basis = qr(np.vstack((normal, g, A)).T, mode='economic', check_finite=False)[0]
    g, normal, A = g @ basis, normal @ basis, A @ basis
    n, k = len(g), len(A)
    objective = np.r_[-g, weights]
    # x = [y, slacks].  slacks >= A y + offsets, slacks >= 0.
    M, rhs = np.c_[-A, np.eye(k)], offsets
    if bound < 1:
        M = np.vstack((M, np.r_[-normal, np.zeros(k)]))
        rhs = np.r_[rhs, -bound]

    def value(y):
        return g @ y - weights @ np.maximum(0., A @ y + offsets)

    candidates = [_support(g, normal, bound), min(0., bound)*normal]
    y0 = max(candidates, key=value)
    start = np.r_[y0, np.maximum(0., A @ y0 + offsets)]
    result = minimize(
        lambda x: objective @ x, start, method='SLSQP', jac=lambda x: objective,
        bounds=[(None, None)]*n + [(0., None)]*k,
        constraints=[
            dict(type='ineq', fun=lambda x: M @ x - rhs, jac=lambda x: M),
            dict(type='ineq', fun=lambda x: 1.-x[:n] @ x[:n],
                 jac=lambda x: np.r_[-2.*x[:n], np.zeros(k)]),
        ], options={'ftol': 1e-12, 'maxiter': 160},
    )
    if np.isfinite(result.x).all():
        candidates.append(_project(result.x[:n], normal, bound))
    y = max(candidates, key=value)
    # For every 0 <= lambda <= weights the affine objective minus
    # lambda.(Ay+c) upper bounds the penalized reward. Optimize that affine
    # function exactly over the cap to certify even a non-success SLSQP exit.
    lam = np.clip(getattr(result, 'multipliers', np.zeros(k))[:k], 0., weights)
    if not np.isfinite(lam).all():
        lam = np.zeros(k)
    u = g - A.T @ lam
    upper = u @ _support(u, normal, bound) - lam @ offsets
    gap = max(0., float(upper-value(y)))
    return basis @ y, gap, int(result.nit)


@torch.no_grad()
def solve(F, g, b, gap, delta, G, c, w):
    """Maximize g.x - sum_i w_i [G_i.x+c_i]_+ under cost and KL limits.

    F is SPD on the first actor axis. Inputs are CPU tensors (or arrays).
    Return a float64 CPU tensor and JSON scalar diagnostics. If the original
    cost is infeasible, keep at least 98% of the maximum achievable decrease
    with local penalties, or take full cost recovery without them. A positive
    gap with zero cost gradient has no first-order remedy and yields zero.
    """
    def array(x):
        if torch.is_tensor(x):
            x = x.detach().cpu().double().numpy()
        a = np.asarray(x, dtype=np.float64)
        if not np.isfinite(a).all():
            raise ValueError('nonfinite input to trust-region solver')
        return a

    F, g, b, G, c, w = map(array, (F, g, b, G, c, w))
    gap, delta = float(gap), float(delta)
    if not math.isfinite(gap) or not math.isfinite(delta) or delta <= 0:
        raise ValueError('expected a finite gap and positive finite delta')
    if g.ndim != 2 or not g.size or b.shape != g.shape or F.shape != (len(g), len(g)):
        raise ValueError('expected g,b [D,A] and F [D,D]')
    if G.shape == (0,):
        G = G.reshape((0, *g.shape))
    if c.ndim != 1 or w.shape != c.shape or G.shape != (c.size, *g.shape) or (w < 0).any():
        raise ValueError('expected G [K,D,A], c,w [K] and nonnegative w')
    if not np.allclose(F, F.T, atol=1e-12, rtol=1e-8):
        raise ValueError('F must be symmetric')
    L = cholesky(F, lower=True, check_finite=False)
    radius = math.sqrt(2.*delta)
    rows = np.concatenate((g[None], b[None], G), axis=0)
    tmp = solve_triangular(L, rows.transpose(1, 0, 2).reshape(len(g), -1),
                           lower=True, check_finite=False)
    rows = radius * tmp.reshape(len(g), len(rows), -1).transpose(1, 0, 2).reshape(len(rows), -1)
    reward, cost, barriers = rows[0], rows[1], rows[2:]
    capacity = float(np.linalg.norm(cost))
    infeasible = gap > capacity
    blocked = infeasible and capacity == 0.
    normal = cost / capacity if capacity else np.zeros_like(cost)
    if infeasible:
        bound = -.98 if (w > 0).any() else -1.
    else:
        bound = -gap / capacity if capacity and gap > -capacity else 1.

    # Fold constant-sign hinges into the linear part. Normalize only the
    # crossing rows, retaining the original units in their penalty weights.
    size = np.linalg.norm(barriers, axis=1)
    fixed = (c >= size) & (w > 0)
    use = (np.abs(c) < size) & (w > 0)
    linear = reward - barriers[fixed].T @ w[fixed]
    nit, certificate = 0, 0.
    if blocked:
        y = np.zeros_like(cost)
    elif not use.any() or bound <= -1:
        y = _support(linear, normal, bound)
    else:
        weights = w[use]*size[use]
        scale = max(np.linalg.norm(linear), weights.max(), 1e-100)
        y, cert, nit = _reduced(linear/scale, normal, bound, barriers[use]/size[use,None],
                                c[use]/size[use], weights/scale)
        y = _project(y, normal, bound)
        certificate = float(cert*scale)
    step = solve_triangular(L.T, radius*y.reshape(g.shape), check_finite=False)
    before = float(w @ np.maximum(0., c))
    after = float(w @ np.maximum(0., c + barriers @ y))
    gain = float(reward @ y)
    diag = dict(qp_infeasible=bool(infeasible), qp_no_recovery=bool(blocked),
                qp_cost_before=gap, qp_cost_after=float(gap+cost @ y),
                qp_capacity=capacity, qp_trust=float(delta*(y @ y)),
                qp_hinge_before=before, qp_hinge_after=after,
                qp_objective=gain-after, qp_reward=gain, qp_duality_gap=certificate,
                qp_converged=bool(not blocked and (nit == 0 or cert < 1e-6)),
                qp_iterations=nit, qp_local_count=int(c.size))
    if not np.isfinite(step).all() or not all(map(math.isfinite, diag.values())):
        raise FloatingPointError('nonfinite trust-region solution')
    return torch.from_numpy(step), diag
