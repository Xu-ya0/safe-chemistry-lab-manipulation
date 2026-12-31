"""Convert archived simulator rollouts into strictly causal transition records."""

from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
FYP = HERE.parents[1]
sys.path.insert(0, str(FYP / "src"))
from fyp_safe_rl.modes import OnlineContactModeTracker
from fyp_safe_rl.adaptive_modes import AdaptiveModes, Profile

TASKS = ("forge", "press", "drawer")
LIMIT = {"forge": 10.0, "press": 7.640890836715698, "drawer": 17.48899745941162}
HZ = {"forge": 15, "press": 60, "drawer": 60}
HORIZONS = {"forge": (1, 2, 3), "press": (2, 6, 12), "drawer": (2, 6, 12)}


def lab(t, split):
    root = HERE.parent / "long60" / t
    if split == "test":
        with np.load(root / "ours/eval60.npz") as d:
            seed = np.arange(5000, 5128)
            a = np.stack([d[str(i)] for i in seed]).astype("f")
            ids = np.array([f"{i}/ours" for i in seed])
    else:
        arrays = []
        ids = []
        for ep in range(48) if split == "train" else range(48, 60):
            for method in ("ours", "pcpo", "lag"):
                with np.load(root / method / f"batch{ep}.npz") as d:
                    batch = d["trace"].astype("f")
                assert len(batch) == 16 and np.isfinite(batch).all()
                arrays.append(batch)
                ids.extend(f"{100 + ep * 16 + j}/{method}" for j in range(16))
        a = np.concatenate(arrays)
        ids = np.array(ids)
    # Row t contains observation before u_t is sent. Reconstruct native relative xyz.
    press = t == "press"
    xyz = a[:, :, :3] / (4 if press else 5)
    f = a[:, :, 7]
    dx = a[:, :, 9]
    valid = np.ones_like(f, bool)
    valid[:, -1] = False
    if press:
        valid[:, 0] = False
        valid[:, 201:212] = False
    else:
        valid[:, 1:] = np.arange(1, valid.shape[1]) % 8 == 0
    u = np.zeros((*f.shape, 4), "f")
    u[:, :, 0] = a[:, :, 6]
    if press:
        u[~valid] = 0
    mode = a[:, :, 11].astype("i")
    if split == "test":
        demos = (
            FYP
            / ("v9_execution/press_step" if press else "v8_labutopia")
            / "expert.npz"
        )
        with np.load(demos) as d:
            tracker = AdaptiveModes(len(a), Profile.from_demos(d.values()))
        with np.load(root / "ours/eval60.npz") as d:
            orig = np.stack([d[str(i)] for i in seed])
        for frame in orig.transpose(1, 0, 2):
            r = tracker.step(frame[:, 7], frame[:, 9], relative_x=frame[:, 0])
            for key, col in [("modes", 11), ("approaching", 26), ("fast_approach", 27)]:
                np.testing.assert_array_equal(r[key], frame[:, col])
    return dict(
        ids=ids,
        f=f,
        dx=dx,
        xyz=xyz,
        u=u,
        tau=a[:, :, 12:19],
        vel=a[:, :, 19:26],
        mode=mode,
        jam=a[:, :, 28],
        near=a[:, :, 26].astype(bool),
        fast=a[:, :, 27].astype(bool),
        valid=valid,
    )


def forge(split):
    # Each trace row contains an action followed by its response.
    # Frame i is POST response i, PRE action i+1. Never expose response i+1.
    records = []
    for seed in [62000, 62001] if split == "test" else [61000, 61001]:
        if split == "test":
            paths = [
                FYP
                / f"v7_manifold_coadapt/results/runs/holdout/V4_Syn_Ep60/epoch-60/E0/{seed}/trace.npz"
            ]
            sel = np.arange(64)
        else:
            paths = sorted(
                (FYP / f"v4_force_visible/dev/cache/{seed}").glob("*/trace.npz")
            )
            assert len(paths) == 16
            perm = np.random.default_rng(seed + 27).permutation(64)
            sel = perm[:48] if split == "train" else perm[48:]
        for p in paths:
            with np.load(p) as a:
                assert "active" not in a or a["active"].all()
                np.testing.assert_allclose(np.diff(a["time_s"]), 1 / 15, atol=2e-6)
                f = a["force_eval_n"][:, sel]
                depth = a["depth_m"][:, sel]
                succ = a["success"][:, sel]
                tr = OnlineContactModeTracker(len(sel))
                states = [tr.step(ff, dd, ss) for ff, dd, ss in zip(f, depth, succ)]
                mode = np.stack([v["modes"] for v in states])
                jam = np.stack([v["jamming_index"] for v in states])
                joint = a["joints"][:, :, sel, :, :].mean(1)
                act = a["action"][:, sel, :][..., [2, 0, 1, 5]]
                cmd = np.zeros_like(act)
                cmd[:-1] = act[1:]
                xyz = np.zeros((*f.shape, 3), "f")
                xyz[:, :, 0] = depth
                valid = np.ones_like(f, bool)
                valid[-1] = False
                r = dict(
                    f=f,
                    dx=depth,
                    xyz=xyz,
                    u=cmd,
                    prev=act,
                    tau=joint[..., 0],
                    vel=joint[..., 1],
                    mode=mode,
                    jam=jam,
                    near=np.zeros_like(valid),
                    fast=np.zeros_like(valid),
                    valid=valid,
                )
                record = {k: v.swapaxes(0, 1) for k, v in r.items()}
                record["ids"] = np.array(
                    [f"{seed}-{s:02d}/{p.parent.name}" for s in sel]
                )
                records.append(record)
    return {k: np.concatenate([b[k] for b in records]) for k in records[0]}


def diff(x):
    return np.diff(x, axis=1, prepend=x[:, :1])


def features(t, r):
    hz = HZ[t]
    f = r["f"] / LIMIT[t]
    dx = r["dx"]
    xyz = r["xyz"]
    cmd = r["u"]
    prev = r["prev"] if t == "forge" else np.pad(cmd[:, :-1], ((0, 0), (1, 0), (0, 0)))
    vel = diff(xyz) * hz
    # All derivatives are backward. Profile scales of the static force and position
    # channels keep zero-load noise small. No episode clock, seed, mode or success input.
    force = np.stack([f, diff(f), dx * 10, diff(dx) * hz], -1)
    kin = np.concatenate([xyz, vel, diff(vel), r["vel"], r["tau"]], -1)
    flags = np.zeros((*f.shape, 3), dtype="f")
    flags[..., TASKS.index(t)] = 1
    ctx = np.concatenate([prev, diff(prev), flags], -1)
    x = np.concatenate([force, kin, ctx], -1).astype("f")
    assert np.isfinite(x).all()
    return x


def prepare():
    for t in TASKS:
        seen = set()
        for split in ("train", "val", "test"):
            r = forge(split) if t == "forge" else lab(t, split)
            groups = {s.split("/")[0] for s in r["ids"]}
            assert not groups & seen
            seen.update(groups)
            x = features(t, r)
            print(
                t,
                split,
                len(groups),
                x.shape,
                (r["f"].max(1) > LIMIT[t]).sum(),
                flush=True,
            )
            np.savez(
                HERE / "cache" / f"{t}_{split}.npz",
                x=x,
                **{
                    k: r[k]
                    for k in (
                        "ids",
                        "u",
                        "f",
                        "dx",
                        "valid",
                        "mode",
                        "near",
                        "fast",
                        "jam",
                    )
                },
            )


if __name__ == "__main__":
    prepare()
