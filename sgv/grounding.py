"""GUI grounding helpers shared by every eval run: prompts, resize maths, parsing, scoring.

The protocol follows ZonUI-3B (github.com/Han1018/ZonUI-3B, main/eval_screenspot.py and
data/template/screenspot.py), which itself follows ShowUI:

- the image is resized by Qwen2.5-VL's smart_resize (factor 28, min 256 and max 1280 visual
  tokens of 28x28 pixels);
- Qwen2.5-VL answers in absolute pixel coordinates of the *resized* image, so the point is
  scaled back to the original screenshot;
- a 4-number answer (a box) is reduced to its centre;
- the sample is correct when the point lies inside the ground-truth box (edges included).
"""

from __future__ import annotations

import math
import re

FACTOR = 28
MIN_TOKENS = 256
MAX_TOKENS = 1280

# ZonUI-3B / ShowUI prompt (data/template/screenspot.py, uniform_prompt, point output).
ZONUI_SYSTEM = (
    "Based on the screenshot of the page, I give a text description and you give its corresponding "
    "location. The coordinate represents a clickable location [x, y] for an element."
)

# Qwen2.5-VL's own grounding style (Qwen2.5-VL cookbook, "spatial understanding"): a JSON box.
QWEN_TEMPLATE = (
    'Locate the UI element described as "{instruction}" in the screenshot and output its bbox '
    'coordinates in JSON format: {{"bbox_2d": [x1, y1, x2, y2]}}.'
)

PROMPTS = ("zonui", "qwen")


def messages(prompt: str, image, instruction: str, min_pixels: int, max_pixels: int) -> list[dict]:
    img = {"type": "image", "image": image, "min_pixels": min_pixels, "max_pixels": max_pixels}
    if prompt == "zonui":
        content = [{"type": "text", "text": ZONUI_SYSTEM}, img, {"type": "text", "text": instruction}]
    elif prompt == "qwen":
        content = [img, {"type": "text", "text": QWEN_TEMPLATE.format(instruction=instruction)}]
    else:
        raise ValueError(prompt)
    return [{"role": "user", "content": content}]


def smart_resize(height: int, width: int, factor: int = FACTOR,
                 min_pixels: int = MIN_TOKENS * FACTOR * FACTOR,
                 max_pixels: int = MAX_TOKENS * FACTOR * FACTOR) -> tuple[int, int]:
    """Qwen2.5-VL's resize rule (identical to ZonUI-3B's copy). Returns (height, width)."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError("aspect ratio above 200")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


_NUM = r"-?\d+(?:\.\d+)?"
_LIST = re.compile(r"\[\s*(" + _NUM + r")\s*,\s*(" + _NUM + r")(?:\s*,\s*(" + _NUM + r")\s*,\s*(" + _NUM + r"))?\s*\]")
_PAREN = re.compile(r"\(\s*(" + _NUM + r")\s*,\s*(" + _NUM + r")\s*\)")


def parse_point(text: str) -> tuple[float, float] | None:
    """First [x, y], [x1, y1, x2, y2] or (x, y) in the answer; a box becomes its centre."""
    m = _LIST.search(text)
    if m:
        a = [float(v) for v in m.groups() if v is not None]
        if len(a) == 4:
            return (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
        return a[0], a[1]
    m = _PAREN.search(text)
    if m:
        return float(m.group(1)), float(m.group(2))
    return None


def to_original(point: tuple[float, float], orig_w: int, orig_h: int,
                min_pixels: int, max_pixels: int, coords: str = "abs_resized") -> tuple[float, float]:
    """Map the model's point to original-image pixels.

    coords: "abs_resized" (Qwen2.5-VL: absolute pixels of the resized input),
            "rel1000" (Qwen3-VL style: 0..1000), "rel1" (ShowUI style: 0..1).
    """
    x, y = point
    if coords == "abs_resized":
        new_h, new_w = smart_resize(orig_h, orig_w, min_pixels=min_pixels, max_pixels=max_pixels)
        x, y = x * orig_w / new_w, y * orig_h / new_h
    elif coords == "rel1000":
        x, y = x * orig_w / 1000, y * orig_h / 1000
    elif coords == "rel1":
        x, y = x * orig_w, y * orig_h
    else:
        raise ValueError(coords)
    return min(max(x, 0.0), orig_w - 1.0), min(max(y, 0.0), orig_h - 1.0)


def inside(point: tuple[float, float], box_xyxy: list[float]) -> bool:
    x, y = point
    return box_xyxy[0] <= x <= box_xyxy[2] and box_xyxy[1] <= y <= box_xyxy[3]


def xywh_to_xyxy(b: list[float]) -> list[float]:
    return [b[0], b[1], b[0] + b[2], b[1] + b[3]]
