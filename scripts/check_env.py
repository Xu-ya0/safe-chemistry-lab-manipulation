"""Environment checker for SafeManifold-RL (Level 1 offline vs Level 2/3 Isaac Sim training)."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

VENDORED_WEIGHTS = [
    'vendor/encoder_v1/loto/models/without_drawer_42.pt',
    'vendor/encoder_v1/loto/models/without_drawer_73.pt',
    'vendor/encoder_v1/loto/models/without_drawer_109.pt',
    'vendor/encoder_v1/loto/models/without_press_42.pt',
    'vendor/encoder_v1/loto/models/without_press_73.pt',
    'vendor/encoder_v1/loto/models/without_press_109.pt',
    'diagnostics/profile_drawer.pt',
    'diagnostics/profile_press.pt',
    'p2/calibration/close_drawer/contact.pt',
    'p2/calibration/press/contact.pt',
    'p7/guide/close_drawer.pt',
    'p7/guide/press.pt',
    'p8/vector/weights/close_drawer_dual.pt',
    'p8/vector/weights/close_drawer_single.pt',
    'p8/vector/weights/press_dual.pt',
    'p8/vector/weights/press_single.pt',
    'p8/vector/weights/close_drawer_replay.pt',
    'p8/vector/weights/press_replay.pt',
    'p9/advance/weights/close_drawer_dual.pt',
    'p9/advance/weights/close_drawer_single.pt',
    'p9/advance/weights/press_dual.pt',
    'p9/advance/weights/press_single.pt',
    'p6/geometry/dimensions.json',
    'p10/dev/windows/close_drawer/windows.json',
    'p10/dev/windows/press/windows.json',
]


def check_item(label, ok, detail=''):
    tag = '[OK]' if ok else '[MISSING]'
    msg = f'  {tag:9s} {label}'
    if detail:
        msg += f'  ({detail})'
    print(msg)
    return ok


def main():
    print('=== SafeManifold-RL Environment Check ===')
    print(f'Repo root: {ROOT}')
    print(f'Python   : {sys.executable} ({sys.version.split()[0]})')

    print('\n[Level 1] 离线复现统计与图表依赖：')
    ok_l1 = True
    for pkg in ('numpy', 'pandas', 'scipy', 'matplotlib'):
        try:
            __import__(pkg)
            check_item(f'Python package: {pkg}', True)
        except Exception as e:
            ok_l1 &= check_item(f'Python package: {pkg}', False, str(e))
    csv_ok = (ROOT / 'p10/rl_pilot/results/formal_m5_drawer/eval_episodes.csv').is_file()
    ok_l1 &= check_item('Archived verified CSVs', csv_ok, 'p10/rl_pilot/results/formal_m5_drawer/')

    print('\n[Level 1/2] 仓库内置预训练权重与运行时配置（约 21 MB）：')
    w_ok = True
    for rel in VENDORED_WEIGHTS:
        p = ROOT / rel
        if not p.is_file():
            w_ok &= check_item(rel, False)
    if w_ok:
        check_item(f'All {len(VENDORED_WEIGHTS)} vendored weights & runtime JSONs', True)

    ok_cpu = check_item('Python >= 3.11', sys.version_info >= (3, 11))
    for pkg in ('torch', 'gymnasium'):
        try:
            __import__(pkg)
            check_item(f'CPU regression: {pkg}', True)
        except ImportError as exc:
            ok_cpu &= check_item(f'CPU regression: {pkg}', False, str(exc))
    print('\n[Level 2/3] Isaac Sim 仿真训练与复现外部依赖：')
    ok_sim = True
    try:
        import torch
        cuda = torch.cuda.is_available()
        detail = f'torch {torch.__version__}, CUDA={cuda}'
        if cuda:
            detail += f' ({torch.cuda.get_device_name(0)})'
        ok_sim &= check_item('PyTorch / CUDA', cuda, detail)
    except Exception as e:
        ok_sim &= check_item('PyTorch / CUDA', False, str(e))

    lab_dir = Path(os.environ.get('LABUTOPIA_DIR', str(ROOT.parent / 'v8_labutopia/LabUtopia')))
    ok_sim &= check_item('LABUTOPIA_DIR', (lab_dir / 'main.py').is_file(), str(lab_dir))

    panda_dir = Path(os.environ.get('PANDA_ASSET_DIR', str(lab_dir.parent / 'panda')))
    for usd in ('f5.1.usd', 'cabinet.usd'):
        ok_sim &= check_item(f'Asset {usd}', (panda_dir / usd).is_file(), str(panda_dir / usd))

    dp_env = os.environ.get('DP_WEIGHTS_DIR')
    if dp_env:
        dp_base = Path(dp_env)
    elif (ROOT / 'weights/dp').exists():
        dp_base = ROOT / 'weights/dp'
    else:
        dp_base = ROOT.parent / 'Our-V1-Universal/fast5/unified_10n/weights'

    for task in ('close_drawer', 'press'):
        td = dp_base / task
        files_ok = all((td / fn).exists() for fn in ('policy.ckpt', 'policy.yaml', 'normalize.ckpt'))
        ok_sim &= check_item(f'Frozen DP weights ({task})', files_ok, str(td))

    print('\n=== Summary ===')
    print(f'Level 1 (离线复现统计 & 出图): {"READY" if ok_l1 else "MISSING PACKAGES"}')
    print(f'P0 CPU regression: {"READY" if ok_cpu and w_ok and ok_l1 else "MISSING DEPENDENCIES"}')
    print(f'Level 2/3 (simulation prerequisites only): {"FILES FOUND" if (ok_sim and w_ok and ok_cpu) else "NOT READY (see [MISSING] above)"}')
    if not ok_sim:
        print('\n提示：配置外部依赖路径示例：')
        print('  export LABUTOPIA_DIR=/path/to/LabUtopia')
        print('  export PANDA_ASSET_DIR=/path/to/panda')
        print('  export DP_WEIGHTS_DIR=/path/to/dp_weights   # 下含 close_drawer/ 与 press/')
        print('  export PYTHON_BIN=/path/to/isaacsim_or_visualdp/bin/python')
    return 0 if ok_l1 else 1


if __name__ == '__main__':
    raise SystemExit(main())
