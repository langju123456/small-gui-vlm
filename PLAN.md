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

## Step 2 — LoRA SFT (fixed 2026-12-01, before the full run; a 16-image smoke run came first)

Recipe from ZonUI-3B stage 1 (`stage1.sh`, `data/dset_shared_grounding.py`), kept where the T4 allows:
- base `Qwen/Qwen2.5-VL-3B-Instruct`, LoRA r 8, alpha 16 (dropout 0.05) on the language model's
  attention and MLP projections; vision tower frozen;
- one screenshot per sample, up to 30 of its elements as consecutive user/assistant turns
  ("multi-turn streaming"); the first turn carries the same system text and image as the eval prompt;
- answer = the element's point in absolute pixels of the resized image, e.g. `[412, 233]`; loss on
  answer tokens only; 256–1280 visual tokens; lr 1e-4 with warm-up then cosine decay; batch 1.

Deviations forced by the free budget (Kaggle T4, no bf16, sessions ≤ 12 h):
- data: 750 screenshots from each of four ZonUI sources, seed 0 — ShowUI-desktop, ShowUI-web-8k,
  AMEX-8k (mobile), UGround-V1-8k (mixed) — i.e. their stage-1 and stage-2 sources in one stage,
  3,000 screenshots against their ~70k sample-visits per stage;
- gradient accumulation 16 instead of 48 (≈190 optimizer steps for one pass);
- fp16 weights with fp32 LoRA parameters and a gradient scaler instead of bf16; logits only at answer
  positions;
- stop at one pass over the 3,000 screenshots or 210 minutes, whichever comes first.

Two seeds (0 and 1: data order and LoRA init) on the two T4s, same data. Each adapter is merged and
evaluated with the step-1 protocol on ScreenSpot-v2 (all 1,272) and the same Pro subset.

Order: the full step-2 kernel was started while the step-1 kernel was still running (Kaggle only
returns a kernel's files when it ends), i.e. before the ZonUI-3B protocol check came back. If that check
fails, the saved adapters are re-evaluated with the corrected protocol; if the cause also touches the
training targets (resize or coordinate maths), step 2 is rerun.

Reported: accuracy per seed with bootstrap 95% intervals, the paired difference against `base_zonui`
(same instructions, bootstrap over instructions), per-split accuracy, parse-failure rate, training
loss curve, samples seen, peak GPU memory. A gain is called real only if both seeds' paired
intervals exclude 0.
## Step 3 — GRPO with a rule reward (to be fixed before its run)

Reward = point inside the box (+ format). Implementation: an existing open GRPO trainer for VLMs
(TRL `GRPOTrainer`, VLM-R1 / GUI-R1 recipes, or mlx-vlm's GRPO if it fits the Mac's limits).

## Step 4 — quantization (fixed 2026-12-01 before the run)

On the Mac with MLX (`sgv/mlx_eval.py`), under the machine limits (MLX memory limit 16 GB, cache limit
1 GB, batch 1, `nice -n 15 taskpolicy -b`, one GPU job at a time):
- data: a fixed ScreenSpot-v2 subset, 20 instructions from each of the 6 splits, seed 0 (120);
- same prompt layout and resize rule as the transformers runs (the screenshot is resized with
  smart_resize before the processor, so answers are in resized pixels and mapped back the same way);
- models: `mlx-community/Qwen2.5-VL-3B-Instruct-bf16` and `-4bit` first (method check), then the
  step-2/3 model merged and converted to bf16 and 4-bit;
- reported: accuracy (bootstrap 95%), paired 4-bit − bf16 difference, median seconds per answer,
  prompt and generation tokens/s, peak MLX memory.
## Step 5 — reward reliability (to be fixed before its run)

How often the point-in-box reward disagrees with a stricter check and with a VLM judge, and what
reward hacking shows up during GRPO.
