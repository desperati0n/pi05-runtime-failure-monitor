<div align="center">

# π0.5 Runtime Failure Monitor & Denoising Forensics

**Lightweight Frozen-VLM Failure Detection (`0.27M` Params, `91.7%` Online Recall), Multi-Sample Flow-ODE Forensics, and Pixel-Exact State-Rollback Evaluation on `π0.5 (2.3B)`**

**English** | [**简体中文**](README_zh.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)](https://pytorch.org/)
[![CPU Tests](https://img.shields.io/badge/CPU%20Tests-3%2F3%20Passing-22C55E.svg)](tests/test_monitor_and_stats.py)
[![HF Checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Safetensors%20Weights-FFD21E.svg)](https://huggingface.co/<HF_USERNAME>/pi05-metaworld-runtime-monitor)
[![Companion Repo](https://img.shields.io/badge/Companion-SmolVLA%20Cross--Attn%20LoRA-0EA5E9.svg)](https://github.com/desperati0n/smolvla-cross-attn-lora-diagnostics)

</div>

---

## 1. Motivation: Two Internal Failure Regimes in Flow-Matching VLAs

Why can't action-variance heuristics alone catch VLA execution failures? Sampling 32 parallel Flow-ODE denoising trajectories on closed-loop failure frames (`SmolVLA`, LIBERO-Long) reveals **two fundamentally distinct numerical regimes**:

<p align="center">
  <img src="assets/fig_denoising_regimes.png" width="98%" alt="32-sample ODE denoising trajectories across healthy, phantom completion, and deep stall states"/><br/>
  <sub><b>32-sample Flow-ODE forensics:</b> (Col 1) Healthy contact concentrates tightly (<code>dir_cos=+0.99</code>); (Col 2) <b>Confident Phantom Completion</b>: even at <code>p_fail=0.78</code>, the Action Expert stays razor-confident (<code>dir_cos=+0.93</code>, straightness <code>0.97</code>) while carrying empty air toward the goal; (Cols 3–5) <b>Deep Stall</b>: the 32-sample action fan fractures across directions (<code>dir_cos=+0.41</code>).</sub>
</p>

Because **action-space variance misses confident phantom completions**, reliable failure detection must read the **frozen VLM representation** rather than only Action-Expert dispersion.

---

## 2. Frozen-VLM Online Failure Monitor (`0.27M`) & Pixel-Exact Rollback Eval

On frozen [`tiantianx/pi05_metaworld`](https://huggingface.co/tiantianx/pi05_metaworld) (`2.3B`, `H=10`, `max_steps=200`), we train a lightweight **`266,497`-parameter `FailureLogitHead`** directly on mean-pooled frozen PaliGemma prefix features (`D=2048`), calibrated in **raw-logit space** (`τ_logit = 0.5325`, avoiding sigmoid saturation clipping).

To measure true **causal post-detection recovery** without pseudo-pairing artifacts, every triggered episode (`79/79`) is rolled back to the exact MuJoCo physics state at trigger time and verified at **zero pixel difference** against unperturbed base continuations:

<p align="center">
  <img src="assets/fig3_pi05_monitor_and_recovery.png" width="98%" alt="pi0.5 online failure monitor and pixel-exact rollback causal evaluation"/>
</p>

| MetaWorld Task (`N=25` / task, `H=10`) | Online Det TPR | Online Det FPR | Frozen `π0.5` Base | `Detect + DSRL` | `Δ` (`R / H`) | Exact McNemar `p` |
|---|---:|---:|---:|---:|---|---:|
| `coffee-push-v3` | `100.0%` | `75.0%` | `4/25` (`16%`) | `4/25` (`16%`) | `+0.0pp` (`R=1, H=1`) | `1.0000` |
| `push-back-v3` | `100.0%` | `14.3%` | `7/25` (`28%`) | **`17/25` (`68%`)** | **`+40.0pp` (`R=10, H=0`)** | **`0.0020`** |
| `sweep-into-v3` | `100.0%` | `15.4%` | `13/25` (`52%`) | `15/25` (`60%`) | `+8.0pp` (`R=2, H=0`) | `0.5000` |
| `peg-unplug-side-v3` | `88.9%` | `31.2%` | `16/25` (`64%`) | `15/25` (`60%`) | `-4.0pp` (`R=0, H=1`) | `1.0000` |
| `bin-picking-v3` | `58.3%` | `15.4%` | `13/25` (`52%`) | `14/25` (`56%`) | `+4.0pp` (`R=1, H=0`) | `1.0000` |
| **Pooled (`N=125`, 79/79 pixel-exact)** | **`91.7%`** | `24.5%` | `53/125` (`42.4%`) | **`65/125` (`52.0%`)** | **`+9.6pp` (`R=14, H=2`)** | **`0.0042`** |

---

## 3. Honest Scope Disclosure & Pure Test-Time Boundaries

- **Observation Scope**: `FailureLogitHead` consumes **only** frozen PaliGemma vision-language prefix features (`2048D`, zero privileged simulator state), achieving calibration `AUROC = 0.9502` and `91.7% (66/72)` online recall across all 5 tasks. The 5 task-specific DSRL `NoiseActor` checkpoints read a `46D` simulator state vector (`obs, obj-ee, goal-obj, step/max_steps`).
- **Detection vs. Recovery Asymmetry**: Even with `46D` simulator state, initial-noise steering (`DSRL`) is strongly task-specific—rescuing **`10/18 (55.6%)`** triggered true failures on `push-back-v3`, but only **`4/48 (8.3%)`** across the remaining 4 tasks (`46/100 → 48/100, p=0.6875`).
- **Companion Test-Time Wall on Frozen `π0.5`**:
  - Masking explicit `State:` tokens only during the first 2 denoising steps (`Early-2`) is absorbed **`94%–98.5%`** by the remaining 8 rectified-flow ODE steps (`0/30` rescued), while masking all 10 steps collapses healthy `push-v3` (`80.0% → 6.7%`).
  - Physically retreating to the initial arm pose and running Best-of-8 resampling still yields **`0/10`** on `pick-place-v3` failure snapshots.

---

## Quickstart

```bash
git clone https://github.com/desperati0n/pi05-runtime-failure-monitor.git
cd pi05-runtime-failure-monitor
pip install -r requirements.txt
pytest -v
```

Load the published `FP32 safetensors` failure monitor directly from Hugging Face:

```python
from src.adapters import FailureLogitHead

monitor = FailureLogitHead.from_pretrained(
    repo_id="<HF_USERNAME>/pi05-metaworld-runtime-monitor",
    subfolder="failure_logit_head_h10",
)
# feat: (B, 2048) mean-pooled frozen PaliGemma prefix features
# trigger_mask = monitor.should_trigger(feat)   # default tau_logit = 0.5325
```

Regenerate the benchmark figure from `results/pi05_monitor_dsrl_paired.json`:

```bash
python scripts/generate_figures.py
python scripts/load_from_hf.py --repo-id <HF_USERNAME>/pi05-metaworld-runtime-monitor
```

---

## Repository Structure

```text
pi05-runtime-failure-monitor/
├── README.md / README_zh.md                # Bilingual documentation (EN / 简体中文)
├── assets/                                 # Denoising regimes forensics & paired rollback figure
├── results/pi05_monitor_dsrl_paired.json   # Exact verified 5-task metrics & calibration stats
├── scripts/
│   ├── generate_figures.py                 # Regenerate Fig. 3 directly from results JSON
│   └── load_from_hf.py                     # CLI loader for HF safetensors checkpoints
├── src/
│   ├── adapters/failure_head.py            # FailureLogitHead (0.27M) & DSRL NoiseActor (0.15M)
│   ├── evaluation/paired_stats.py          # Exact McNemar, bootstrap CI, AUROC, obs0_hash
│   └── utils/determinism.py                # MSAA=0, TF32=off, deterministic seeding helpers
└── tests/test_monitor_and_stats.py         # 3 fast CPU unit tests
```

## Related Repository & Acknowledgments

- Companion repository: [**`smolvla-cross-attn-lora-diagnostics`**](https://github.com/desperati0n/smolvla-cross-attn-lora-diagnostics) — `0.47%`-parameter Cross-Attention LoRA (`+22.5pp`, zero catastrophic forgetting) and 4-way physical Jacobian diagnostics on frozen-VLM `SmolVLA 450M`.
- Built upon [`tiantianx/pi05_metaworld`](https://huggingface.co/tiantianx/pi05_metaworld), [MetaWorld](https://github.com/Farama-Foundation/Metaworld), and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO). Licensed under the [MIT License](LICENSE).
