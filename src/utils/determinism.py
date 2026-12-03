"""Deterministic headless MuJoCo + PyTorch evaluation helpers.

Prevents three subtle reproducibility pitfalls identified during MetaWorld VLA evaluation:
  1. Headless EGL MSAA drift (``VLA_HEADLESS_MSAA=0``)
  2. TF32 matmul drift across GPU architectures (disable TF32 + set highest FP32 precision)
  3. Unseeded ``np.random`` calls inside environment resets (pseudo-pairing bug)
"""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def configure_deterministic_eval(seed: int = 2026) -> None:
    """Lock headless rendering, PyTorch matmul precision, and RNG streams."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("EGL_PLATFORM", "surfaceless")
    os.environ["VLA_HEADLESS_MSAA"] = "0"

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
