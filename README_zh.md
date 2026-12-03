<div align="center">

# π0.5 在线失败检测与恢复测试

**在冻结的 `π0.5 (2.3B)` 上接一个 `0.27M` 参数的小分类头实时监测失败，再把仿真状态回退到报警那一刻，测一测报警之后到底能不能救回来。**

[**English**](README.md) | **简体中文**

[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)](https://pytorch.org/)
[![CPU Tests](https://img.shields.io/badge/CPU%20Tests-3%2F3%20Passing-22C55E.svg)](tests/test_monitor_and_stats.py)
[![HF Checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Safetensors%20Weights-FFD21E.svg)](https://huggingface.co/desperati0n/pi05-metaworld-runtime-monitor)
[![Companion Repo](https://img.shields.io/badge/Companion-SmolVLA%20Cross--Attn%20LoRA-0EA5E9.svg)](https://github.com/desperati0n/smolvla-cross-attn-lora-diagnostics)

</div>

---

## 摘要

预训练好的流匹配 VLA 直接跑操作任务时，仍有相当一部分回合会失败（例如冻结的 `π0.5 2.3B` 在 5 个 MetaWorld 任务上有 `57.6%` 的失败率）。如果想在彻底超时之前把机械臂拉回来，第一步是尽早发现“这局要坏了”。一个很自然的想法是多采几条动作轨迹看方差大不大，但我们在流匹配 VLA 的失败帧上（`SmolVLA` / `LIBERO-Long`）并行采 32 条 Flow-ODE 轨迹后发现，除了重度卡死时轨迹会明显散开（`dir_cos=+0.41 / +0.44`），模型还经常出现**空手直奔终点**的失败——明明没抓到东西，32 条轨迹却笔直一致地往前走（`dir_cos=+0.93`），动作方差根本拦不住。

因此，我们绕开动作方差，直接在冻结 `π0.5 (2.3B)` 的 PaliGemma 前缀特征（均值池化 `2048D`，不吃仿真器状态）上接了一个只有 `0.27M` 参数的两层 MLP（`FailureLogitHead`），并在未经过 sigmoid 的原始 logit 空间定阈值（`τ_logit=0.5325`）。在 5 个 MetaWorld 任务（`N=125`, `H=10`）上，这套监测头达到了校准 `AUROC = 0.9502`、`91.7% (66/72)` 的在线召回率（误报 `24.5%`）。

发现失败只是前半段，更关键的问题是：**报警之后，靠不改主干权重的恢复策略能不能真的把这局救活？** 为了排除配对误差，我们对全部 `79/79` 个触发报警的回合做了精准 MuJoCo 状态回退（逐像素对齐原版轨迹），并接入按任务训练的初始噪声控制策略（`DSRL`，输入 `46D` 仿真状态）做对照。结果 5 任务整体成功率从 `42.4%` 提到 `52.0%`（`+9.6pp`，救 `14` 掉 `2`, `p=0.0042`），但几乎所有增益都集中在浅卡死的 `push-back-v3` 上（`28% → 68%`，救回 `10/18` 真失败），其余 4 个任务合起来只救回 `4/48 (8.3%)`；另外测过的两种纯推理期方案（前 2 步遮掉 `State:` token 和退回起点做 `Best-of-8` 重采样）救回率均为 `0`。

**核心结论**：直接读冻结 VLM 特征可以低成本、跨任务地把失败抓出来；但在冻结主干的前提下，“发现失败”和“真正救回来”之间隔着很大一道坎——调整初始噪声只对少数浅卡死有效，很难跨任务泛化。

---

## 1. 为什么不能只靠“动作方差大”判断失败？

做流匹配 VLA 失败检测时，一个常见思路是多采样几条动作轨迹，看方差是不是变大了。但在闭环失败帧上并行采 32 条 Flow-ODE 轨迹（`SmolVLA`, LIBERO-Long）后，会发现失败分成两种截然不同的情况：

<p align="center">
  <img src="assets/fig_denoising_regimes.png" width="98%" alt="32条去噪轨迹对比：正常抓握、空手继续走、原地卡死"/><br/>
  <sub><b>32 条并行去噪轨迹对比（<code>SmolVLA</code> / <code>LIBERO-Long</code>）：</b>（列 1）正常抓握时轨迹高度一致（<code>dir_cos=+0.99</code>）；（列 2）<b>空手继续走</b>：明明没抓住东西（失败概率已到 <code>0.78</code>），动作模型却一点都不犹豫，32 条轨迹笔直奔向终点（<code>dir_cos=+0.93</code>，笔直度 <code>0.97</code>）；（列 3）<b>卡死过渡态</b>（<code>step=450, dir_cos=+0.77</code>）；（列 4–5）<b>重度卡死</b>（<code>step=420 / 310</code>）：32 条轨迹往各个方向散开（<code>dir_cos=+0.41 / +0.44</code>）。</sub>
</p>

因为**动作方差根本拦不住“空手很自信地往终点走”这类失败**，想把失败测全，得直接看冻结的 VLM 视觉语言特征，而不是只盯动作输出。

---

## 2. 冻结 VLM 监测头（`0.27M`）与精准状态回退评测

在冻结的 [`tiantianx/pi05_metaworld`](https://huggingface.co/tiantianx/pi05_metaworld)（`2.3B`, 动作块 `H=10`, 单局上限 `200` 步）上，我们把 PaliGemma 前缀特征做均值池化（`2048` 维），上面接一个只有 **`266,497` 参数的两层 MLP（`FailureLogitHead`）** 来实时预警。阈值直接定在没过 sigmoid 的 logit 上（`τ_logit = 0.5325`），避免概率贴近 1 之后阈值拉不开。

为了测准“报警之后换策略到底救活了多少局”，我们对全部 `79/79` 个触发报警的回合做了 MuJoCo 物理状态保存和回退，并确认不介入时回退续跑的画面和原版逐像素完全一致：

<p align="center">
  <img src="assets/fig3_pi05_monitor_and_recovery.png" width="98%" alt="pi0.5 在线检测与回退恢复结果"/>
</p>

| MetaWorld 任务（每任务 `N=25`, `H=10`） | 在线召回 TPR | 在线误报 FPR | 原版冻结 `π0.5` | `检测 + DSRL` | 配对变化（救回 / 变差） | McNemar `p` |
|---|---:|---:|---:|---:|---|---:|
| `coffee-push-v3` | `100.0%` | `75.0%` | `4/25` (`16%`) | `4/25` (`16%`) | `+0.0pp` (`救 1 / 掉 1`) | `1.0000` |
| `push-back-v3` | `100.0%` | `14.3%` | `7/25` (`28%`) | **`17/25` (`68%`)** | **`+40.0pp` (`救 10 / 掉 0`)** | **`0.0020`** |
| `sweep-into-v3` | `100.0%` | `15.4%` | `13/25` (`52%`) | `15/25` (`60%`) | `+8.0pp` (`救 2 / 掉 0`) | `0.5000` |
| `peg-unplug-side-v3` | `88.9%` | `31.2%` | `16/25` (`64%`) | `15/25` (`60%`) | `-4.0pp` (`救 0 / 掉 1`) | `1.0000` |
| `bin-picking-v3` | `58.3%` | `15.4%` | `13/25` (`52%`) | `14/25` (`56%`) | `+4.0pp` (`救 1 / 掉 0`) | `1.0000` |
| **5 任务合计（`N=125`，79/79 精确回退）** | **`91.7%`** | `24.5%` | `53/125` (`42.4%`) | **`65/125` (`52.0%`)** | **`+9.6pp` (`救 14 / 掉 2`)** | **`0.0042`** |

---

## 3. 实验边界与几点说明

- **输入信息不同，先说清楚**：`FailureLogitHead` **只看冻结 PaliGemma 的 `2048D` 视觉语言特征**（不用任何仿真器内部状态），在 5 个任务上做到校准 `AUROC = 0.9502`、在线召回 **`91.7% (66/72)`**；而用作恢复对照的 5 个任务专用 DSRL `NoiseActor`（调整去噪初始噪声）输入的是 `46D` 仿真器状态向量（`obs, obj-ee, goal-obj, step/max_steps`）。
- **发现失败容易，靠调噪声救回来很难**：即使给了 `46D` 仿真状态，调初始噪声（`DSRL`）也非常挑任务——在 `push-back-v3` 上救回了 **`10/18 (55.6%)`** 的真失败，但在其余 4 个任务上加起来只救回 **`4/48 (8.3%)`**（`46/100 → 48/100, p=0.6875`）。
- **同期试过的两种纯推理期恢复也没救回来**：
  - 只在去噪前 2 步遮掉 `State:` token（想逼模型多看图像），结果后面 8 步去噪把改动吸收掉了 **`94%–98.5%`**（`0/30` 救回）；如果 10 步全遮掉，原本能做对的 `push-v3` 会直接从 `80.0%` 掉到 `6.7%`。
  - 在 `pick-place-v3` 的失败状态上先把机械臂退回起始位置，再做 `Best-of-8` 重采样，依然是 **`0/10`**。

---

## 快速开始

```bash
git clone https://github.com/desperati0n/pi05-runtime-failure-monitor.git
cd pi05-runtime-failure-monitor
pip install -r requirements.txt
pytest -v
```

直接从 Hugging Face 加载 `FP32 safetensors` 监测头：

```python
from src.adapters import FailureLogitHead

monitor = FailureLogitHead.from_pretrained(
    repo_id="desperati0n/pi05-metaworld-runtime-monitor",
    subfolder="failure_logit_head_h10",
)
# feat: (B, 2048) 均值池化后的冻结 PaliGemma 前缀特征
# trigger_mask = monitor.should_trigger(feat)   # 默认阈值 tau_logit = 0.5325
```

从 `results/pi05_monitor_dsrl_paired.json` 重绘图表或验证下载权重：

```bash
python scripts/generate_figures.py
python scripts/load_from_hf.py --repo-id desperati0n/pi05-metaworld-runtime-monitor
```

> **代码范围说明**：本仓库开源了 `FailureLogitHead` 与 `DSRL NoiseActor` 核心模块、配对统计检验工具、5 任务回退实测结果 JSON、绘图脚本、Hugging Face 权重与 CPU 单元测试；如需完整闭环仿真评测，还需搭配上游 `π0.5` + `metaworld` + `mujoco` 运行环境。

---

## 相关仓库与致谢

- 姊妹仓库：[**`smolvla-cross-attn-lora-diagnostics`**](https://github.com/desperati0n/smolvla-cross-attn-lora-diagnostics) —— 冻结 VLM `SmolVLA 450M` 的 `0.47%` Cross-Attention LoRA 微调与物体移位失效分析。
- 基于 [`tiantianx/pi05_metaworld`](https://huggingface.co/tiantianx/pi05_metaworld)、[MetaWorld](https://github.com/Farama-Foundation/Metaworld) 与 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) 构建，采用 [MIT License](LICENSE) 开源。
