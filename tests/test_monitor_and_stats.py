"""Fast CPU unit tests for FailureLogitHead, DSRL NoiseActor, and paired rollback stats."""
from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import pytest
import torch

from src.adapters import FailureLogitHead, NoiseActor
from src.evaluation import auroc_exact, mcnemar_exact_p, obs0_hash, paired_bootstrap_ci


def test_failure_head_shapes_and_safetensors_roundtrip() -> None:
    head = FailureLogitHead(dim=2048, hidden=128)
    assert head.count_parameters() == 266_497
    head.eval()
    feat = torch.randn(4, 2048)
    logits = head(feat)
    probs = head.predict_failure_prob(feat)
    assert logits.shape == (4,)
    assert probs.shape == (4,)
    assert torch.all((probs >= 0.0) & (probs <= 1.0))

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "head_test"
        head.save_pretrained(out_dir)
        reloaded = FailureLogitHead.from_local_dir(out_dir)
    assert float((head(feat) - reloaded(feat)).abs().max().item()) == 0.0


def test_noise_actor_bounds_and_param_count() -> None:
    actor = NoiseActor(state_dim=46, noise_dim=4, magnitude=2.5, hidden=256)
    assert actor.count_parameters() == 147_208
    s = torch.randn(5, 46)
    w = actor(s)
    assert w.shape == (5, 4)
    assert float(w.abs().max().item()) <= 2.5 + 1e-6


def test_paired_rollback_stats() -> None:
    assert pytest.approx(mcnemar_exact_p(14, 2), abs=1e-5) == 0.004181
    assert pytest.approx(mcnemar_exact_p(10, 0), abs=1e-5) == 0.001953125
    assert auroc_exact([False, False, True, True], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert paired_bootstrap_ci([False] * 10, [True] * 10) == (1.0, 1.0)
    assert len(obs0_hash(np.zeros((8, 8, 3), dtype=np.uint8), np.zeros((39,), dtype=np.float32))) == 16
