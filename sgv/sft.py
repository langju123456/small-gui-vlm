"""LoRA SFT for GUI grounding, following ZonUI-3B stage 1 within a T4 budget.

Sample = one screenshot with up to `num_turn` of its elements as consecutive user/assistant turns
(ShowUI / ZonUI "multi-turn streaming"): turn 1 carries the system text, the image and the first
instruction; later turns carry only an instruction. Every answer is the element's point in absolute
pixels of the resized image, e.g. "[412, 233]". Loss only on answer tokens.

T4 has no bf16: the base model is held in fp16, LoRA weights in fp32, forward under fp16 autocast
with a gradient scaler. Logits are computed only at answer positions (logits_to_keep) to save memory.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

from sgv.grounding import FACTOR, MAX_TOKENS, MIN_TOKENS, ZONUI_SYSTEM, smart_resize


def to_resized_point(point, w: int, h: int, min_px: int, max_px: int) -> list[int]:
    nh, nw = smart_resize(h, w, min_pixels=min_px, max_pixels=max_px)
    x, y = point
    if max(x, y) <= 1.5:  # relative 0..1 coordinates
        x, y = x * w, y * h
    return [max(0, min(round(x * nw / w), nw - 1)), max(0, min(round(y * nh / h), nh - 1))]


def build_messages(image, elements: list[dict], w: int, h: int, min_px: int, max_px: int) -> list[dict]:
    msgs = []
    for i, el in enumerate(elements):
        if i == 0:
            content = [{"type": "text", "text": ZONUI_SYSTEM},
                       {"type": "image", "image": image, "min_pixels": min_px, "max_pixels": max_px},
                       {"type": "text", "text": el["instruction"]}]
        else:
            content = [{"type": "text", "text": el["instruction"]}]
        msgs.append({"role": "user", "content": content})
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": str(to_resized_point(el["point"], w, h, min_px, max_px))}]})
    return msgs


class KeepHead:
    """Wraps lm_head so it only projects the hidden states at `idx` (answer positions).

    transformers 4.51's Qwen2.5-VL forward has no logits_to_keep; slicing before the head keeps the
    [sequence x 151,936] logits tensor out of memory.
    """

    def __new__(cls, head):
        import torch

        class _KeepHead(torch.nn.Module):
            def __init__(self, head):
                super().__init__()
                self.head = head
                self.idx = None

            def forward(self, h):
                if self.idx is not None:
                    h = h[:, self.idx]
                return self.head(h)

        return _KeepHead(head)


def answer_mask(input_ids, tok) -> list[int]:
    """1 on assistant answer tokens (incl. the closing <|im_end|>), else 0."""
    ids = input_ids.tolist()
    start = tok.convert_tokens_to_ids("<|im_start|>")
    end = tok.convert_tokens_to_ids("<|im_end|>")
    assistant = tok.encode("assistant\n", add_special_tokens=False)
    mask = [0] * len(ids)
    i = 0
    while i < len(ids):
        if ids[i] == start and ids[i + 1:i + 1 + len(assistant)] == assistant:
            j = i + 1 + len(assistant)
            while j < len(ids) and ids[j] != end:
                mask[j] = 1
                j += 1
            if j < len(ids):
                mask[j] = 1
            i = j
        i += 1
    return mask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--train", required=True, help="json list of {image_path, img_size, element:[...]}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-turn", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=float, default=16)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--max-minutes", type=float, default=240)
    ap.add_argument("--max-samples", type=int, default=0)
    a = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from PIL import Image
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    min_px, max_px = MIN_TOKENS * FACTOR * FACTOR, MAX_TOKENS * FACTOR * FACTOR
    rows = json.load(open(a.train))
    random.shuffle(rows)
    if a.max_samples:
        rows = rows[: a.max_samples]

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.float16,
                                                               attn_implementation="sdpa", device_map="cuda:0")
    proc = AutoProcessor.from_pretrained(a.model, min_pixels=min_px, max_pixels=max_px)
    tok = proc.tokenizer
    model.lm_head = KeepHead(model.lm_head)
    head = model.lm_head
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.05, bias="none",
                     target_modules=r".*model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)")
    model = get_peft_model(model, cfg)
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    total_steps = math.ceil(len(rows) / a.accum)
    warm = max(1, int(a.warmup_frac * total_steps))

    def lr_at(step: int) -> float:
        if step < warm:
            return a.lr * (step + 1) / warm
        return a.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total_steps - warm))))

    log = open(out / "train_log.jsonl", "a")
    t0 = time.time()
    model.train()
    step, micro, seen, skipped = 0, 0, 0, 0
    run_loss, run_tok = 0.0, 0
    for r in rows:
        if (time.time() - t0) / 60 > a.max_minutes:
            break
        try:
            img = Image.open(r["image_path"]).convert("RGB")
        except Exception:  # noqa: BLE001
            skipped += 1
            continue
        w, h = img.size
        els = [e for e in r["element"] if e.get("instruction") and e.get("point")]
        if not els:
            skipped += 1
            continue
        k = min(a.num_turn, len(els))
        els = random.choices(els, k=k) if k < len(els) else random.sample(els, k)
        msgs = build_messages(img, els, w, h, min_px, max_px)
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        image_inputs, _ = process_vision_info(msgs)
        inp = proc(text=[text], images=image_inputs, return_tensors="pt").to("cuda:0")
        mask = answer_mask(inp.input_ids[0], tok)
        # logits at p predict token p+1: keep positions whose next token is an answer token
        keep = [p for p in range(len(mask) - 1) if mask[p + 1]]
        if not keep:
            skipped += 1
            continue
        keep_t = torch.tensor(keep, device="cuda:0")
        targets = inp.input_ids[0, keep_t + 1]
        head.idx = keep_t
        with torch.autocast("cuda", dtype=torch.float16):
            outp = model(**inp, use_cache=False)
        logits = outp.logits[0].float()
        assert logits.shape[0] == len(keep), logits.shape
        loss = torch.nn.functional.cross_entropy(logits, targets)
        scaler.scale(loss / a.accum).backward()
        run_loss += loss.item() * len(keep)
        run_tok += len(keep)
        micro += 1
        seen += 1
        if micro % a.accum == 0:
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0).item()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            rec = {"step": step, "seen": seen, "loss": round(run_loss / max(1, run_tok), 4), "grad_norm": round(gn, 3),
                   "lr": lr_at(step - 1), "scale": scaler.get_scale(), "minutes": round((time.time() - t0) / 60, 2),
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            run_loss, run_tok = 0.0, 0
    head.idx = None
    model.save_pretrained(out / "adapter")
    json.dump({"steps": step, "seen": seen, "skipped": skipped, "minutes": round((time.time() - t0) / 60, 1),
               "rows": len(rows), "seed": a.seed, "num_turn": a.num_turn, "lr": a.lr, "accum": a.accum,
               "lora_r": a.lora_r, "lora_alpha": a.lora_alpha},
              open(out / "train_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
