"""Run one grounding eval (one model, one prompt, one data file) with transformers on one GPU.

python -m sgv.run_eval --model M --processor P --prompt zonui|qwen --data rows.json --out DIR
Writes DIR/preds.jsonl (one line per sample, resumable) and DIR/summary.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from sgv.grounding import FACTOR, MAX_TOKENS, MIN_TOKENS, inside, messages, parse_point, to_original
from sgv.score import summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--processor", required=True)
    ap.add_argument("--prompt", choices=("zonui", "qwen"), required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--deadline", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--adapter", default="", help="LoRA adapter dir, merged into the base before eval")
    a = ap.parse_args()

    import torch
    from PIL import Image
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = json.load(open(a.data))
    if a.limit:
        rows = rows[: a.limit]
    done = {}
    pf = out / "preds.jsonl"
    if pf.exists():
        for line in pf.read_text().splitlines():
            r = json.loads(line)
            done[r["uid"]] = r

    min_px, max_px = MIN_TOKENS * FACTOR * FACTOR, MAX_TOKENS * FACTOR * FACTOR
    dtype = getattr(torch, a.dtype)
    t_load = time.time()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=dtype, attn_implementation="sdpa",
                                                               device_map="cuda:0").eval()
    if a.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload().eval()
    proc = AutoProcessor.from_pretrained(a.processor, min_pixels=min_px, max_pixels=max_px)
    load_s = time.time() - t_load

    with open(pf, "a") as fh:
        for r in rows:
            if r["uid"] in done:
                continue
            if a.deadline and time.time() > a.deadline:
                break
            img = Image.open(r["image_path"]).convert("RGB")
            w, h = img.size
            msgs = messages(a.prompt, img, r["instruction"], min_px, max_px)
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            image_inputs, _ = process_vision_info(msgs)
            inputs = proc(text=[text], images=image_inputs, padding=True, return_tensors="pt").to("cuda:0")
            t0 = time.time()
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False)
            ans = proc.batch_decode(gen[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
            dt = time.time() - t0
            pt = parse_point(ans)
            pred = to_original(pt, w, h, min_px, max_px) if pt else None
            rec = {"uid": r["uid"], "split": r["split"], "img_size": [w, h], "box_xyxy": r["box_xyxy"],
                   "answer": ans, "point_model": pt, "point": pred,
                   "correct": bool(pred and inside(pred, r["box_xyxy"])), "parsed": pt is not None,
                   "seconds": round(dt, 3), "input_tokens": int(inputs.input_ids.shape[1])}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            done[r["uid"]] = rec

    preds = [done[r["uid"]] for r in rows if r["uid"] in done]
    s = summarize(preds)
    s.update({"model": a.model, "adapter": a.adapter, "prompt": a.prompt, "data": a.data, "dtype": a.dtype, "n_rows": len(rows),
              "complete": len(preds) == len(rows), "load_seconds": round(load_s, 1),
              "max_visual_tokens": MAX_TOKENS, "min_visual_tokens": MIN_TOKENS})
    json.dump(s, open(out / "summary.json", "w"), indent=1)
    print(json.dumps({k: s[k] for k in ("n", "accuracy", "ci95", "parse_fail")}))


if __name__ == "__main__":
    main()
