<div align="center">

# π0.5 Runtime Failure Monitor & Recovery Analysis

**A `0.27M` failure detector on top of frozen `π0.5 (2.3B)` VLM features (`91.7%` online recall), paired with exact MuJoCo state-rollback tests measuring how much post-detection recovery actually helps.**

**English** | [**简体中文**](README_zh.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)](https://pytorch.org/)
[![CPU Tests](https://img.shields.io/badge/CPU%20Tests-3%2F3%20Passing-22C55E.svg)](tests/test_monitor_and_stats.py)
[![HF Checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Safetensors%20Weights-FFD21E.svg)](https://huggingface.co/desperati0n/pi05-metaworld-runtime-monitor)
[![Companion Repo](https://img.shields.io/badge/Companion-SmolVLA%20Cross--Attn%20LoRA-0EA5E9.svg)](https://github.com/desperati0n/smolvla-cross-attn-lora-diagnostics)

</div>

---

## Abstract

Pretrained flow-matching VLAs still fail on a large share of closed-loop manipulation rollouts (e.g., `57.6%` failure across 5 MetaWorld tasks on frozen `π0.5 2.3B`). To intervene before an episode times out, the first question is how to catch failures early. A common intuition is to sample multiple action trajectories and watch for high action variance, yet drawing 32 parallel Flow-ODE trajectories on flow-matching VLA failure frames (`SmolVLA` on `LIBERO-Long`) shows why that misses a major failure mode: alongside deep stalls where trajectories fan out (`dir_cos=+0.41 / +0.44`), VLAs frequently perform **confident empty carries** where the grasp already missed (`p_fail=0.78`) while all 32 trajectories still head straight toward the goal (`dir_cos=+0.93`).

Instead of relying on action variance, we attach a lightweight two-layer MLP (`FailureLogitHead`, `0.27M` params) directly to mean-pooled frozen PaliGemma prefix features (`2048D`, zero simulator state) on `π0.5 (2.3B)`, calibrated in raw-logit space (`τ_logit=0.5325`). Across 5 MetaWorld tasks (`N=125`, `H=10`), it reaches calibration `AUROC = 0.9502` and `91.7% (66/72)` online recall (`24.5%` FPR).

Catching failures is only half the story: **once the monitor fires, can a recovery controller actually save the episode without fine-tuning the VLA backbone?** To measure true causal rescue without pairing artifacts, we roll all `79/79` triggered episodes back to the exact MuJoCo state at trigger time (verified zero pixel difference against unperturbed rollouts) and switch to task-specific initial-noise steering (`DSRL`, reading `46D` simulator state). Pooled success improves from `42.4%` to `52.0%` (`+9.6pp`, `14` rescued / `2` hurt, `p=0.0042`), but almost the entire gain comes from `push-back-v3` (`28% → 68%`, `10/18` true failures rescued), whereas the other 4 tasks combined rescue only `4/48 (8.3%)`. Two pure test-time baselines (`Early-2` `State:` token masking and retreat + `Best-of-8` resampling) rescue `0/30` and `0/10` respectively.

**Takeaway**: Reading frozen VLM features yields a cheap, reliable failure monitor across tasks, whereas recovering from a detected failure on a frozen VLA is much harder—initial-noise steering mainly helps shallow stalls and does not generalize cleanly across tasks.

---

## 1. Why Action Variance Alone Misses Failures

A natural idea for flow-matching VLA failure detection is to sample multiple action trajectories and flag high variance. Drawing 32 parallel Flow-ODE trajectories on closed-loop failure frames (`SmolVLA`, LIBERO-Long) shows why that misses a major class of failures:

<p align="center">
  <img src="assets/fig_denoising_regimes.png" width="98%" alt="32-sample ODE denoising trajectories for healthy grasp, confident empty carry, and stall"/><br/>
  <sub><b>32 parallel Flow-ODE trajectories (<code>SmolVLA</code> on <code>LIBERO-Long</code>):</b> (Col 1) Healthy contact clusters tightly (<code>dir_cos=+0.99</code>); (Col 2) <b>Confident empty carry</b>: even when the grasp failed (<code>p_fail=0.78</code>), all 32 trajectories move smoothly and confidently toward the goal (<code>dir_cos=+0.93</code>, straightness <code>0.97</code>); (Col 3) <b>Transition into stuck state</b> (<code>step=450, dir_cos=+0.77</code>); (Cols 4–5) <b>Deep stalls</b> (<code>step=420 / 310</code>): trajectories fan out in conflicting directions (<code>dir_cos=+0.41 / +0.44</code>).</sub>
</p>

Because **action dispersion misses confident empty carries**, a practical monitor needs to read the **frozen VLM representation** rather than only action-space variance.

---

## 2. Frozen-VLM Failure Monitor (`0.27M`) & Exact Rollback Eval

On frozen [`tiantianx/pi05_metaworld`](https://huggingface.co/tiantianx/pi05_metaworld) (`2.3B`, chunk horizon `H=10`, `max_steps=200`), we train a two-layer MLP (`FailureLogitHead`, **`266,497` params**) on mean-pooled frozen PaliGemma prefix features (`2048D`). The trigger threshold is calibrated in **raw-logit space** (`τ_logit = 0.5325`) so high-probability frames do not saturate near `1.0`.

To measure the true causal effect of intervening after a trigger, every triggered episode (`79/79`) saves and restores the exact MuJoCo physics state at trigger time, verified to match unperturbed base rollouts with **zero pixel difference**:

<p align="center">
  <img src="assets/fig3_pi05_monitor_and_recovery.png" width="98%" alt="pi0.5 online failure monitor and state-rollback recovery benchmark"/>
</p>

| MetaWorld Task (`N=25` / task, `H=10`) | Online Recall (TPR) | Online FPR | Frozen `π0.5` Base | `Detect + DSRL` | Paired Change (Rescued / Hurt) | Exact McNemar `p` |
|---|---:|---:|---:|---:|---|---:|
| `coffee-push-v3` | `100.0%` | `75.0%` | `4/25` (`16%`) | `4/25` (`16%`) | `+0.0pp` (`R=1 / H=1`) | `1.0000` |
| `push-back-v3` | `100.0%` | `14.3%` | `7/25` (`28%`) | **`17/25` (`68%`)** | **`+40.0pp` (`R=10 / H=0`)** | **`0.0020`** |
| `sweep-into-v3` | `100.0%` | `15.4%` | `13/25` (`52%`) | `15/25` (`60%`) | `+8.0pp` (`R=2 / H=0`) | `0.5000` |
| `peg-unplug-side-v3` | `88.9%` | `31.2%` | `16/25` (`64%`) | `15/25` (`60%`) | `-4.0pp` (`R=0 / H=1`) | `1.0000` |
| `bin-picking-v3` | `58.3%` | `15.4%` | `13/25` (`52%`) | `14/25` (`56%`) | `+4.0pp` (`R=1 / H=0`) | `1.0000` |
| **Pooled (`N=125`, 79/79 exact rollback)** | **`91.7%`** | `24.5%` | `53/125` (`42.4%`) | **`65/125` (`52.0%`)** | **`+9.6pp` (`R=14 / H=2`)** | **`0.0042`** |

---

## 3. Scope & Negative Results

- **Input scope**: `FailureLogitHead` uses **only** frozen PaliGemma VLM prefix features (`2048D`, no simulator state), reaching calibration `AUROC = 0.9502` and `91.7% (66/72)` online recall across the 5 tasks. The 5 task-specific DSRL `NoiseActor`s used as the recovery baseline read a `46D` simulator state vector (`obs, obj-ee, goal-obj, step/max_steps`).
- **Detection is much easier than noise-steering recovery**: Even with `46D` simulator state, initial-noise steering (`DSRL`) is very task-dependent—rescuing **`10/18 (55.6%)`** triggered true failures on `push-back-v3`, but only **`4/48 (8.3%)`** across the other 4 tasks (`46/100 → 48/100, p=0.6875`).
- **Two pure test-time recovery baselines also failed on frozen `π0.5`**:
  - Masking `State:` tokens during the first 2 denoising steps (`Early-2`) is absorbed **`94%–98.5%`** by the remaining 8 ODE steps (`0/30` rescued), while masking all 10 steps breaks healthy `push-v3` (`80.0% → 6.7%`).
  - Retreating to the start pose and running Best-of-8 resampling on `pick-place-v3` failure snapshots yields **`0/10`**.

---

## Quickstart

```bash
git clone https://github.com/desperati0n/pi05-runtime-failure-monitor.git
cd pi05-runtime-failure-monitor
pip install -r requirements.txt
pytest -v
```

Load the `FP32 safetensors` failure monitor directly from Hugging Face:

```python
from src.adapters import FailureLogitHead

monitor = FailureLogitHead.from_pretrained(
    repo_id="desperati0n/pi05-metaworld-runtime-monitor",
    subfolder="failure_logit_head_h10",
)
# feat: (B, 2048) mean-pooled frozen PaliGemma prefix features
# trigger_mask = monitor.should_trigger(feat)   # default tau_logit = 0.5325
```

Regenerate the benchmark plot from `results/pi05_monitor_dsrl_paired.json` or verify HF checkpoints:

```bash
python scripts/generate_figures.py
python scripts/load_from_hf.py --repo-id desperati0n/pi05-metaworld-runtime-monitor
```

---

## Repository Layout

```text
pi05-runtime-failure-monitor/
├── README.md / README_zh.md                # English / Chinese documentation
├── pyproject.toml                          # Pytest path config
├── assets/                                 # Denoising regime plot & rollback benchmark figure
├── results/pi05_monitor_dsrl_paired.json   # Verified 5-task metrics & calibration stats
├── scripts/
│   ├── generate_figures.py                 # Regenerate Fig. 3 directly from results JSON
│   └── load_from_hf.py                     # Download & verify HF safetensors checkpoints
├── src/
│   ├── adapters/failure_head.py            # FailureLogitHead (0.27M) & DSRL NoiseActor (0.15M)
│   ├── evaluation/paired_stats.py          # Exact McNemar, bootstrap CI, AUROC, obs0_hash
│   └── utils/determinism.py                # MSAA=0, TF32=off, deterministic seeding helpers
└── tests/test_monitor_and_stats.py         # 3 fast CPU unit tests
```

> **Scope note**: This repository packages the `FailureLogitHead` and `DSRL NoiseActor` modules, paired statistical checks, verified 5-task rollback result JSONs, figure scripts, Hugging Face checkpoints, and CPU unit tests. Closed-loop rollouts additionally require the upstream `π0.5` + `metaworld` + `mujoco` runtime.

## Related Repository & Acknowledgments

- Companion repo: [**`smolvla-cross-attn-lora-diagnostics`**](https://github.com/desperati0n/smolvla-cross-attn-lora-diagnostics) — `0.47%`-parameter Cross-Attention LoRA (`+22.5pp`, minimal forgetting) and object-shift perturbation analysis on `SmolVLA 450M`.
- Built on [`tiantianx/pi05_metaworld`](https://huggingface.co/tiantianx/pi05_metaworld), [MetaWorld](https://github.com/Farama-Foundation/Metaworld), and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO). Licensed under the [MIT License](LICENSE).
