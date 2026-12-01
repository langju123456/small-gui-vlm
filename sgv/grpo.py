"""GRPO for GUI grounding with a rule reward, written out in full (no RL library).

Objective: GRPO (DeepSeekMath, arXiv 2402.03300, sec. 4.1) with the choices TRL now uses by default
and that UI-R1 / GUI-R1 use for grounding:
- for each prompt, sample G answers; reward r_i = accuracy (point inside the box) + format (the answer
  parses as one [x, y]); advantage A_i = (r_i - mean) / (std + eps) within the group;
- one gradient step per rollout batch (fully on-policy), so the PPO ratio is 1 and clipping never
  activates; no KL term (beta = 0);
- loss = - mean over answer tokens of A_i * log pi(token), averaged over the group ("grpo" token-level
  normalisation per sequence, then mean over sequences).
Groups whose rewards are all equal carry no signal and are skipped (their advantages are all 0).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

from sgv.grounding import FACTOR, MAX_TOKENS, MIN_TOKENS, ZONUI_SYSTEM, inside, parse_point, smart_resize
from sgv.sft import KeepHead


def rewards_for(text: str, box_xyxy: list[float], w: int, h: int, min_px: int, max_px: int) -> dict:
    """Format: exactly one [x, y] pair. Accuracy: mapped point inside the box (original pixels)."""
    pt = parse_point(text)
    fmt = 1.0 if (pt is not None and text.strip().startswith("[") and text.count("[") == 1) else 0.0
    acc = 0.0
    pred = None
    if pt is not None:
        nh, nw = smart_resize(h, w, min_pixels=min_px, max_pixels=max_px)
        pred = (pt[0] * w / nw, pt[1] * h / nh)
        acc = 1.0 if inside(pred, box_xyxy) else 0.0
    return {"acc": acc, "fmt": fmt, "reward": acc + fmt, "point": pred}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--adapter", default="", help="start from base + this merged SFT adapter")
    ap.add_argument("--train", required=True, help="json list of {image_path, instruction, box_xyxy}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=float, default=16)
    ap.add_argument("--max-minutes", type=float, default=150)
    a = ap.parse_args()

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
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

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.float16,
                                                               attn_implementation="sdpa", device_map="cuda:0")
    if a.adapter:
        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    proc = AutoProcessor.from_pretrained(a.model, min_pixels=min_px, max_pixels=max_px)
    tok = proc.tokenizer
    model.lm_head = KeepHead(model.lm_head)
    head = model.lm_head
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.0, bias="none",
                     target_modules=r".*model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)")
    model = get_peft_model(model, cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    log = open(out / "grpo_log.jsonl", "a")
    samples = open(out / "rollouts.jsonl", "a")
    t0, step, i = time.time(), 0, 0
    while i < len(rows) and (time.time() - t0) / 60 < a.max_minutes:
        batch = rows[i:i + a.prompts_per_step]
        i += a.prompts_per_step
        opt.zero_grad(set_to_none=True)
        stats = {"acc": [], "fmt": [], "skipped_groups": 0, "tokens": 0}
        n_groups_used = sum(1 for _ in batch)
        for r in batch:
            img = Image.open(r["image_path"]).convert("RGB")
            w, h = img.size
            msgs = [{"role": "user", "content": [{"type": "text", "text": ZONUI_SYSTEM},
                                                 {"type": "image", "image": img, "min_pixels": min_px, "max_pixels": max_px},
                                                 {"type": "text", "text": r["instruction"]}]}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ims, _ = process_vision_info(msgs)
            inp = proc(text=[text], images=ims, return_tensors="pt").to("cuda:0")
            plen = inp.input_ids.shape[1]
            model.eval()
            head.idx = None
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                gen = model.generate(**inp, do_sample=True, temperature=a.temperature, top_p=1.0, top_k=0,
                                     max_new_tokens=a.max_new_tokens, num_return_sequences=a.group)
            comps = gen[:, plen:]
            texts = tok.batch_decode(comps, skip_special_tokens=True)
            rw = [rewards_for(t, r["box_xyxy"], w, h, min_px, max_px) for t in texts]
            rewards = torch.tensor([x["reward"] for x in rw], dtype=torch.float32)
            stats["acc"] += [x["acc"] for x in rw]
            stats["fmt"] += [x["fmt"] for x in rw]
            samples.write(json.dumps({"step": step, "uid": r.get("uid"), "texts": texts, "rewards": rewards.tolist(),
                                      "box": r["box_xyxy"], "img_size": [w, h],
                                      "points": [x["point"] for x in rw]}) + "\n")
            if float(rewards.std()) < 1e-6:
                stats["skipped_groups"] += 1
                continue
            adv = (rewards - rewards.mean()) / (rewards.std() + 1e-4)
            model.train()
            for g in range(a.group):
                c = comps[g]
                eos = (c == tok.eos_token_id) | (c == tok.pad_token_id)
                L = int(eos.nonzero()[0]) + 1 if eos.any() else len(c)
                c = c[:L]
                ids = torch.cat([inp.input_ids[0], c]).unsqueeze(0)
                am = torch.ones_like(ids)
                keep = torch.arange(plen - 1, plen - 1 + L, device="cuda:0")
                head.idx = keep
                with torch.autocast("cuda", dtype=torch.float16):
                    o = model(input_ids=ids, attention_mask=am, pixel_values=inp.pixel_values,
                              image_grid_thw=inp.image_grid_thw, use_cache=False)
                logp = torch.log_softmax(o.logits[0].float(), -1).gather(1, c.unsqueeze(1)).squeeze(1)
                loss = -(adv[g].to(logp.device) * logp.mean()) / (a.group * n_groups_used)
                scaler.scale(loss).backward()
                stats["tokens"] += L
        head.idx = None
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0).item()
        if math.isfinite(gn):
            scaler.step(opt)
        scaler.update()
        step += 1
        rec = {"step": step, "prompts": i, "acc": round(sum(stats["acc"]) / len(stats["acc"]), 4),
               "fmt": round(sum(stats["fmt"]) / len(stats["fmt"]), 4), "skipped_groups": stats["skipped_groups"],
               "grad_norm": round(gn, 4) if math.isfinite(gn) else None, "minutes": round((time.time() - t0) / 60, 2),
               "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        samples.flush()
        print(json.dumps(rec), flush=True)
    head.idx = None
    model.save_pretrained(out / "adapter")
    json.dump({"steps": step, "prompts": i, "minutes": round((time.time() - t0) / 60, 1), **vars(a)},
              open(out / "grpo_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
