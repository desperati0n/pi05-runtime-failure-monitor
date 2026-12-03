"""Runtime failure monitoring head and DSRL noise-space recovery actor for frozen pi0.5.

Exact parameter structures matching the evaluated MetaWorld checkpoints:
  - ``FailureLogitHead`` (266,497 params): reads mean-pooled frozen PaliGemma prefix features (D=2048)
    and outputs a raw failure logit calibrated at ``tau_logit = 0.5325`` (avoiding sigmoid clipping).
  - ``NoiseActor`` (147,208 params): maps compact proprioceptive/task state (D=46) to a bounded
    4D temporally-aliased initial flow noise offset (magnitude 2.5).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors


class FailureLogitHead(nn.Module):
    """Lightweight online failure detector on frozen pi0.5 PaliGemma prefix features (D=2048)."""

    def __init__(self, dim: int = 2048, hidden: int = 128, tau_logit: float = 0.5324766874313352) -> None:
        super().__init__()
        self.dim = int(dim)
        self.hidden = int(hidden)
        self.tau_logit = float(tau_logit)
        self.net = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Dropout(0.20),
            nn.Linear(self.dim, self.hidden),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(self.hidden, 1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat).squeeze(-1)

    @torch.no_grad()
    def predict_failure_prob(self, feat: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(feat))

    @torch.no_grad()
    def should_trigger(self, feat: torch.Tensor, tau_logit: float | None = None) -> torch.Tensor:
        thr = self.tau_logit if tau_logit is None else float(tau_logit)
        return self.forward(feat) >= thr

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save_pretrained(self, save_dir: str | Path, extra_metadata: dict[str, Any] | None = None) -> None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu().float().contiguous() for k, v in self.state_dict().items()}
        save_safetensors(sd, str(out_dir / "model.safetensors"))
        cfg: dict[str, Any] = {
            "model_type": "FailureLogitHead",
            "dim": self.dim,
            "hidden": self.hidden,
            "tau_logit": self.tau_logit,
            "tau_prob": float(1.0 / (1.0 + math.exp(-self.tau_logit))),
            "trainable_params": self.count_parameters(),
        }
        if extra_metadata:
            cfg.update(extra_metadata)
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    @classmethod
    def from_local_dir(cls, model_dir: str | Path, device: str | torch.device = "cpu") -> "FailureLogitHead":
        d = Path(model_dir)
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        head = cls(dim=int(cfg["dim"]), hidden=int(cfg["hidden"]), tau_logit=float(cfg["tau_logit"]))
        sd = load_safetensors(str(d / "model.safetensors"), device=str(device))
        head.load_state_dict(sd, strict=True)
        return head.to(device).eval()

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        subfolder: str = "failure_logit_head_h10",
        device: str | torch.device = "cpu",
        revision: str | None = None,
    ) -> "FailureLogitHead":
        from huggingface_hub import hf_hub_download

        cfg_path = hf_hub_download(repo_id=repo_id, filename="config.json", subfolder=subfolder, revision=revision)
        weights_path = hf_hub_download(
            repo_id=repo_id, filename="model.safetensors", subfolder=subfolder, revision=revision
        )
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        head = cls(dim=int(cfg["dim"]), hidden=int(cfg["hidden"]), tau_logit=float(cfg["tau_logit"]))
        sd = load_safetensors(weights_path, device=str(device))
        head.load_state_dict(sd, strict=True)
        return head.to(device).eval()


class NoiseActor(nn.Module):
    """Bounded latent-noise recovery actor (DSRL-NA style) for frozen flow-matching VLA."""

    def __init__(self, state_dim: int = 46, noise_dim: int = 4, magnitude: float = 2.5, hidden: int = 256) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.noise_dim = int(noise_dim)
        self.magnitude = float(magnitude)
        self.hidden = int(hidden)

        layers: list[nn.Module] = []
        for in_dim in (self.state_dim, self.hidden, self.hidden):
            layers.extend((nn.Linear(in_dim, self.hidden), nn.LayerNorm(self.hidden), nn.SiLU()))
        self.body = nn.Sequential(*layers)
        self.mean = nn.Linear(self.hidden, self.noise_dim)
        self.log_std = nn.Linear(self.hidden, self.noise_dim)
        with torch.no_grad():
            self.mean.weight.mul_(0.01)
            self.mean.bias.zero_()

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.magnitude * self.mean(self.body(state)).tanh()

    def sample(self, state: torch.Tensor, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.body(state)
        mean = self.mean(hidden)
        log_std = self.log_std(hidden).clamp(-5.0, 1.0)
        eps = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
        z = mean + log_std.exp() * eps
        log_normal = -0.5 * (eps.square() + math.log(2.0 * math.pi)) - log_std
        log_jacobian = math.log(self.magnitude) + 2.0 * (math.log(2.0) - z - F.softplus(-2.0 * z))
        return self.magnitude * z.tanh(), (log_normal - log_jacobian).sum(-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
