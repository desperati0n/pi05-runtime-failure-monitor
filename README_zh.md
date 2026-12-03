<div align="center">

# π0.5 运行时失败监控与流去噪内部取证

**冻结 VLM 的超轻量在线失败检测头（`0.27M` 参 · `91.7%` 在线召回）、多样本 Flow-ODE 去噪云取证与逐像素回滚因果评测（`π0.5 2.3B`）**

[**English**](README.md) | **简体中文**

[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)](https://pytorch.org/)
[![CPU Tests](https://img.shields.io/badge/CPU%20Tests-3%2F3%20Passing-22C55E.svg)](tests/test_monitor_and_stats.py)
[![HF Checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Safetensors%20Weights-FFD21E.svg)](https://huggingface.co/<HF_USERNAME>/pi05-metaworld-runtime-monitor)
[![Companion Repo](https://img.shields.io/badge/Companion-SmolVLA%20Cross--Attn%20LoRA-0EA5E9.svg)](https://github.com/desperati0n/smolvla-cross-attn-lora-diagnostics)

</div>

---

## 1. 研究动机：流匹配 VLA 的两类内部失败态

为什么单靠动作方差/不确定度无法抓全 VLA 的执行失败？在闭环失败帧上采样 32 条并行 Flow-ODE 去噪轨迹（`SmolVLA`, LIBERO-Long），可以直接看到**两种数值结构截然相反的失败机制**：

<p align="center">
  <img src="assets/fig_denoising_regimes.png" width="98%" alt="32样本ODE去噪轨迹：健康接触、自信假完成与深度卡死"/><br/>
  <sub><b>32 样本 Flow-ODE 内部取证：</b>（列 1）健康接触时轨迹高度收束（<code>dir_cos=+0.99</code>）；（列 2）<b>自信假完成态</b>：即使失败概率已达 <code>p_fail=0.78</code>，动作专家依然极度笃定（<code>dir_cos=+0.93</code>，笔直度 <code>0.97</code>），空手直奔终点；（列 3–5）<b>深度卡死态</b>：32 条动作轨迹向各方向撕裂（<code>dir_cos=+0.41</code>）。</sub>
</p>

正因为**动作专家自身方差抓不住“自信假完成”**，可靠的在线失败监控必须直接读取**冻结 VLM 的语义-视觉前缀表征**。

---

## 2. 冻结 VLM 在线失败监控头（`0.27M`）与逐像素回滚评测

在冻结 [`tiantianx/pi05_metaworld`](https://huggingface.co/tiantianx/pi05_metaworld)（`2.3B`, `H=10`, `max_steps=200`）上，我们在均值池化后的冻结 PaliGemma 前缀特征（`D=2048`）上训练了仅 **`266,497` 参数的 `FailureLogitHead`**，并直接在**原始 logit 空间**标定阈值（`τ_logit = 0.5325`，规避 sigmoid 饱和截断）。

为了严格测量报警后的**真实因果救回率**（排除伪配对偏差），全部 `79/79` 个报警回合均回滚到触发瞬间的精确 MuJoCo 物理状态，并逐帧核验与原生续跑的**零像素差异**：

<p align="center">
  <img src="assets/fig3_pi05_monitor_and_recovery.png" width="98%" alt="pi0.5 在线失败监控与逐像素回滚因果评测"/>
</p>

| MetaWorld 任务（每任务 `N=25`, `H=10`） | 在线检测 TPR | 在线误报 FPR | 冻结 `π0.5` 基线 | `Detect + DSRL` | 配对净变化（救 / 伤） | 精确 McNemar `p` |
|---|---:|---:|---:|---:|---|---:|
| `coffee-push-v3` | `100.0%` | `75.0%` | `4/25` (`16%`) | `4/25` (`16%`) | `+0.0pp`（`R=1, H=1`） | `1.0000` |
| `push-back-v3` | `100.0%` | `14.3%` | `7/25` (`28%`) | **`17/25` (`68%`)** | **`+40.0pp`（`R=10, H=0`）** | **`0.0020`** |
| `sweep-into-v3` | `100.0%` | `15.4%` | `13/25` (`52%`) | `15/25` (`60%`) | `+8.0pp`（`R=2, H=0`） | `0.5000` |
| `peg-unplug-side-v3` | `88.9%` | `31.2%` | `16/25` (`64%`) | `15/25` (`60%`) | `-4.0pp`（`R=0, H=1`） | `1.0000` |
| `bin-picking-v3` | `58.3%` | `15.4%` | `13/25` (`52%`) | `14/25` (`56%`) | `+4.0pp`（`R=1, H=0`） | `1.0000` |
| **5 任务汇总（`N=125`，79/79 逐像素回滚）** | **`91.7%`** | `24.5%` | `53/125` (`42.4%`) | **`65/125` (`52.0%`)** | **`+9.6pp`（`R=14, H=2`）** | **`0.0042`** |

---

## 3. 诚实口径声明与纯推理期恢复边界

- **输入口径**：`FailureLogitHead` **仅读取冻结 PaliGemma 视觉语言前缀特征（`2048D`，零特权仿真状态）**，在 5 任务上做到校准 `AUROC = 0.9502` 与 **`91.7% (66/72)`** 在线召回；5 个按任务训练的 DSRL `NoiseActor` 则读取 `46D` 仿真状态向量（`obs, obj-ee, goal-obj, step/max_steps`）。
- **检测易、恢复难的非对称性**：即便提供 `46D` 仿真状态，初始噪声操控（`DSRL`）仍高度单任务化——在 `push-back-v3` 上救回了 **`10/18 (55.6%)`** 已报警真失败，但在其余 4 个任务上合计仅救回 **`4/48 (8.3%)`**（`46/100 → 48/100, p=0.6875`）。
- **冻结 `π0.5` 上的同期纯推理期壁垒**：
  - 仅在去噪前 2 步屏蔽显式 `State:` token（`Early-2`）会被剩余 8 步 Rectified Flow ODE 吸收 **`94%–98.5%`**（救回 `0/30`），而全程 10 步屏蔽会把健康 `push-v3` 砸崩（`80.0% → 6.7%`）；
  - 物理退回起始手位后再做 `Best-of-8` 重采样，在 `pick-place-v3` 失败快照上仍为 **`0/10`**。

---

## 快速开始

```bash
git clone https://github.com/desperati0n/pi05-runtime-failure-monitor.git
cd pi05-runtime-failure-monitor
pip install -r requirements.txt
pytest -v
```

直接从 Hugging Face 加载 `FP32 safetensors` 在线失败监控头：

```python
from src.adapters import FailureLogitHead

monitor = FailureLogitHead.from_pretrained(
    repo_id="<HF_USERNAME>/pi05-metaworld-runtime-monitor",
    subfolder="failure_logit_head_h10",
)
# feat: (B, 2048) 均值池化后的冻结 PaliGemma 前缀隐状态
# trigger_mask = monitor.should_trigger(feat)   # 默认校准阈值 tau_logit = 0.5325
```

从 `results/pi05_monitor_dsrl_paired.json` 一键复现主图：

```bash
python scripts/generate_figures.py
python scripts/load_from_hf.py --repo-id <HF_USERNAME>/pi05-metaworld-runtime-monitor
```

---

## 关联仓库与致谢

- 姊妹仓库：[**`smolvla-cross-attn-lora-diagnostics`**](https://github.com/desperati0n/smolvla-cross-attn-lora-diagnostics) —— 冻结 VLM `SmolVLA 450M` 的 `0.47%` 跨注意力接口 LoRA（`+22.5pp` 且零遗忘）与四元物理雅可比因果诊断。
- 基于 [`tiantianx/pi05_metaworld`](https://huggingface.co/tiantianx/pi05_metaworld)、[MetaWorld](https://github.com/Farama-Foundation/Metaworld) 与 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) 构建，采用 [MIT License](LICENSE) 开源。
