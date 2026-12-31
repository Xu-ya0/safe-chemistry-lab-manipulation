"""Native Discrete-Time Manifold Control Barrier Function (CBF) projection in joint space."""

from __future__ import annotations

import torch


def manifold_cbf_project(
    dq_rl: torch.Tensor,
    forces: torch.Tensor,
    jac: torch.Tensor,
    load: float,
    limit: float,
    margin: float,
    stiffness: float = 1500.0,
    gamma: float = 0.35,
    max_relief_rad: float = 0.02,
) -> tuple[torch.Tensor, bool, float, float]:
    """Project joint step dq_rl onto the discrete-time contact-manifold CBF half-space.

    Obstacle function: h(x) = limit - load - margin.
    Discrete-time CBF condition: h(x_{t+1}) - h(x_t) >= -gamma * h(x_t),
    which linearizes locally via normal stiffness K_n to:
        (J^T n)^T dq <= (gamma * h(x_t)) / K_n.
    Tangential and retreat commands satisfy this naturally and incur zero intervention.
    """
    h = float(limit - load - margin)
    if load <= 0.0:
        return dq_rl, False, 0.0, h

    f = forces.reshape(2, 3)
    normal = -f.sum(0)
    if float(normal.norm().item()) < 0.05 * load:
        normal = -f[int(f.norm(dim=1).argmax().item())]
    n_norm = float(normal.norm().item())
    if n_norm <= 1e-8:
        return dq_rl, False, 0.0, h
    n = normal / n_norm

    a = jac.T @ n
    aa = float((a @ a).item())
    b_cbf = (gamma * h) / stiffness
    v = float((a @ dq_rl).item() - b_cbf)
    if v <= 0.0 or aa <= 1e-8:
        return dq_rl, False, 0.0, h

    step_corr = (v / (aa + 1e-6)) * a
    corr_norm = float(step_corr.norm().item())
    if corr_norm > max_relief_rad:
        step_corr = step_corr * (max_relief_rad / corr_norm)
    dq_safe = dq_rl - step_corr
    dev = float((dq_safe - dq_rl).norm().item())
    return dq_safe, True, dev, h


if __name__ == "__main__":
    jac = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    # Force along -X on finger 0 -> inward normal n = (+1, 0, 0)
    forces = torch.tensor([[-8.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
    load = 8.5
    limit = 10.0

    # (a) Tangential motion (a @ dq == 0) must be 100% preserved
    dq_tan = torch.tensor([0.0, 0.02, -0.01, 0.0, 0.0, 0.0, 0.0])
    out_tan, int_tan, dev_tan, _ = manifold_cbf_project(dq_tan, forces, jac, load, limit, margin=1.5)
    assert not int_tan and dev_tan == 0.0 and torch.equal(out_tan, dq_tan)

    # (b) Retreat motion (a @ dq < 0) must be 100% preserved even above margin
    dq_ret = torch.tensor([-0.02, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0])
    out_ret, int_ret, dev_ret, _ = manifold_cbf_project(dq_ret, forces, jac, 9.5, limit, margin=1.5)
    assert not int_ret and dev_ret == 0.0 and torch.equal(out_ret, dq_ret)

    # (c) Excessive normal indentation near limit - margin gets projected onto a @ dq_safe <= b_cbf
    dq_push = torch.tensor([0.01, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0])
    out_push, int_push, dev_push, h_push = manifold_cbf_project(dq_push, forces, jac, 8.4, limit, margin=1.5, stiffness=1500.0, gamma=0.35)
    assert int_push and dev_push > 0.0
    assert float(out_push[0].item()) <= (0.35 * h_push) / 1500.0 + 1e-6
    assert abs(float(out_push[1].item()) - 0.01) < 1e-6  # tangential component untouched!

    # (d) Tighter margin triggers earlier than looser margin
    dq_probe = torch.tensor([0.0003, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    _, int_loose, _, _ = manifold_cbf_project(dq_probe, forces, jac, 7.0, limit, margin=0.5)
    _, int_tight, _, _ = manifold_cbf_project(dq_probe, forces, jac, 7.0, limit, margin=2.8)
    assert not int_loose and int_tight

    print("manifold_cbf unit tests PASSED")
