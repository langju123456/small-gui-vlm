# small-gui-vlm

One honest pass of the small-model GUI-agent chain on a 3B vision-language model, on free compute:

```
baseline grounding  →  LoRA SFT  →  GRPO with a rule reward  →  4-bit quantization  →  reward reliability
 (ScreenSpot-v2/Pro)   (ZonUI-3B     (point-in-box reward)       (accuracy, latency,     (does the reward
                        recipe)                                   memory)                 agree with stricter checks?)
```

Base model: `Qwen/Qwen2.5-VL-3B-Instruct`. Every step is fixed in [PLAN.md](PLAN.md) before it runs;
results are reported with bootstrap 95% intervals, including the ones that do not move.

## Status

| step | status | result |
| --- | --- | --- |
| 1. Baseline grounding | running on Kaggle T4 | — |
| 2. LoRA SFT | planned | — |
| 3. GRPO | planned | — |
| 4. Quantization | planned | — |
| 5. Reward reliability | planned | — |

## Evaluation protocol

Copied from ZonUI-3B (`main/eval_screenspot.py`), which follows ShowUI: Qwen2.5-VL `smart_resize`
with 256–1280 visual tokens, greedy decoding, the first point (or box centre) in the answer mapped
from resized-image pixels back to the screenshot, correct if it falls inside the ground-truth box.
A released checkpoint (ZonUI-3B, 86.4 reported on ScreenSpot-v2) is evaluated with the same code as a
protocol check.

## Layout

- `sgv/grounding.py` prompts, resize maths, answer parsing, scoring rule
- `sgv/run_eval.py` one eval run with transformers on one GPU (resumable `preds.jsonl`)
- `sgv/score.py` accuracy, bootstrap intervals, paired differences
- `kaggle/` step scripts and `build.py`, which bundles them into self-contained Kaggle kernels
- `results/` summaries and per-sample predictions pulled back from each run

## References

- ZonUI-3B: arXiv 2506.23491, github.com/Han1018/ZonUI-3B
- ScreenSpot-v2: OS-Atlas, arXiv 2410.23218; ScreenSpot-Pro: arXiv 2504.07981
- Qwen2.5-VL technical report: arXiv 2502.13923
- GRPO for GUI grounding: UI-R1 (arXiv 2503.21620), GUI-R1 (arXiv 2504.10458)

MIT licence.
