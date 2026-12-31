"""Canonical filesystem paths for the FYP workspace and read-only NUSRI assets."""

from pathlib import Path

FYP_ROOT = Path("/home/yy/桌面/FYP")
NUSRI_SAFE_RL_ROOT = Path("/home/yy/桌面/NUSRI FYP/safe RL")
FORGE_CPO_ROOT = NUSRI_SAFE_RL_ROOT / "forge_cpo"
DEFAULT_ISAAC_PYTHON = Path("/home/yy/miniconda3/envs/isaacsim/bin/python")
DEFAULT_PI0_CHECKPOINT = FORGE_CPO_ROOT / "runs/stable_insertion/ppo_warmstart/policy.pt"
RUNS_DIR = FYP_ROOT / "runs"
FIGURES_DIR = FYP_ROOT / "figures"
CONFIGS_DIR = FYP_ROOT / "configs"
