"""Bundle sgv/*.py and one step script into a self-contained Kaggle script kernel.

python kaggle/build.py step1_baseline sgv-step1-baseline
writes kaggle/build/<slug>/{main.py,kernel-metadata.json}. main.py unpacks sgv/ into
/kaggle/working/src and then runs the step script's main().
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
USER = "billina"


def build(step: str, slug: str, gpu: bool = True, env: dict | None = None) -> Path:
    files = {f"sgv/{p.name}": p.read_text() for p in sorted((ROOT / "sgv").glob("*.py"))}
    body = (ROOT / "kaggle" / f"{step}.py").read_text().replace("from __future__ import annotations\n", "")
    main = (
        "from __future__ import annotations\n"
        "import os, sys\n"
        f"FILES = {files!r}\n"
        "for rel, src in FILES.items():\n"
        "    p = os.path.join('/kaggle/working/src', rel)\n"
        "    os.makedirs(os.path.dirname(p), exist_ok=True)\n"
        "    open(p, 'w').write(src)\n"
        "sys.path.insert(0, '/kaggle/working/src')\n"
        f"os.environ.update({(env or {})!r})\n"
        + body
    )
    out = ROOT / "kaggle" / "build" / slug
    out.mkdir(parents=True, exist_ok=True)
    (out / "main.py").write_text(main)
    meta = {
        "id": f"{USER}/{slug}", "title": slug, "code_file": "main.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
        "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
        "model_sources": [], "machine_shape": "NvidiaTeslaT4",
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return out


if __name__ == "__main__":
    extra = dict(kv.split("=", 1) for kv in sys.argv[3:])
    print(build(sys.argv[1], sys.argv[2], env=extra))
