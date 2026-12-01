# Plan (pre-registered; each step is fixed here before its long run)

Goal: one honest pass of the small-model GUI-agent chain on a 3B vision-language model:
baseline grounding → LoRA SFT → GRPO with a rule reward → quantization → reward reliability.
Published recipes are reused; changes forced by the hardware are written down as deviations.

Model: `Qwen/Qwen2.5-VL-3B-Instruct`, the base of ZonUI-3B (arXiv 2506.23491), so the SFT step can
follow a published single-GPU recipe. Qwen3-VL-2B/4B are newer; they answer in 0–1000 relative
coordinates instead of absolute pixels and may be added as a second baseline later.

Compute: Kaggle T4 (16 GB, fp16 only, no bf16) for evaluation and training; the Mac (Apple M4,
GPU use capped at 16 GB, background priority, one job at a time) only for small eval batches,
quantized inference and latency.

## Step 1 — baseline grounding (fixed 2026-12-01 before the run)

Protocol, copied from ZonUI-3B `main/eval_screenspot.py` (itself from ShowUI):
- image resized by Qwen2.5-VL `smart_resize`, factor 28, 256–1280 visual tokens;
- greedy decoding, at most 64 new tokens;
- the first `[x, y]` (or box, reduced to its centre) in the answer, in absolute pixels of the
  resized image, scaled back to the screenshot; correct if inside the ground-truth box.

Data:
- ScreenSpot-v2 (`OS-Copilot/ScreenSpot-v2`), all 1,272 instructions (mobile / desktop / web × text / icon);
  boxes are x, y, w, h.
- ScreenSpot-Pro subset: 200 instructions, seed 0, stratified by `group` in proportion to the full set;
  boxes are x1, y1, x2, y2. Pro screenshots are high-resolution and the 1,280-token cap shrinks
  them a lot, so Pro numbers here are not comparable with the leaderboard (which uses larger caps).

Runs:

| run | model | prompt | data |
| --- | --- | --- | --- |
| base_zonui | Qwen2.5-VL-3B-Instruct | ZonUI/ShowUI point prompt | ScreenSpot-v2 |
| base_qwen | Qwen2.5-VL-3B-Instruct | Qwen JSON-box prompt | ScreenSpot-v2 |
| zonui_zonui | zonghanHZH/ZonUI-3B | ZonUI/ShowUI point prompt | ScreenSpot-v2 |
| base_pro | Qwen2.5-VL-3B-Instruct | ZonUI/ShowUI point prompt | Pro subset |
| zonui_pro | zonghanHZH/ZonUI-3B | ZonUI/ShowUI point prompt | Pro subset |

Primary number: `base_zonui` accuracy with a bootstrap 95% interval (2,000 resamples over instructions).
`base_qwen` is the base model in its own answer format; both are reported.

Protocol check: ZonUI-3B reports 86.4 on ScreenSpot-v2. If `zonui_zonui` lands more than 3 points
away, the protocol differs from theirs (prompt, resize, parsing or dtype) and is fixed before step 2.
Deviation known in advance: fp16 on T4 instead of their bf16 on an RTX 4090.

## Step 2 — LoRA SFT (to be fixed before its run)

Follow ZonUI-3B stage 1: LoRA r 8, alpha 16, lr 1e-4, batch 1 with gradient accumulation, 256–1280
visual tokens, data from their released 8k sets (UGround-V1-8k, ShowUI-web-8k, AMEX-8k). Their full
schedule (12 × 122 steps × 48 accumulation, two stages, ≤ 48 h on a 4090) does not fit the free
budget; the reduced schedule, data size and stopping rule are fixed here before the run.

## Step 3 — GRPO with a rule reward (to be fixed before its run)

Reward = point inside the box (+ format). Implementation: an existing open GRPO trainer for VLMs
(TRL `GRPOTrainer`, VLM-R1 / GUI-R1 recipes, or mlx-vlm's GRPO if it fits the Mac's limits).

## Step 4 — quantization (to be fixed before its run)

4-bit weights (MLX on the Mac; AWQ/GPTQ if a GPU path is available): accuracy drop on a fixed
subset, latency and peak memory.

## Step 5 — reward reliability (to be fixed before its run)

How often the point-in-box reward disagrees with a stricter check and with a VLM judge, and what
reward hacking shows up during GRPO.
