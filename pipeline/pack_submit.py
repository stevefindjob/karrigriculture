"""Pack a submission zip with hybrid agent (torch optional at runtime)."""
from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "submit_hybrid.zip")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    staging = ROOT / "data" / "_submit_staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    # Flattened entry main.py importing local copies
    files = [
        (ROOT / "agents" / "hybrid_agent.py", "hybrid_agent.py"),
        (ROOT / "agents" / "micro_executor.py", "micro_executor.py"),
        (ROOT / "pipeline" / "quant" / "market_bot.py", "market_bot.py"),
        (ROOT / "pipeline" / "features" / "__init__.py", "features.py"),
    ]
    for src, name in files:
        shutil.copy2(src, staging / name)
    ckpt = ROOT / "data" / "checkpoints" / "bc_policy.pt"
    if ckpt.exists():
        shutil.copy2(ckpt, staging / "bc_policy.pt")

    main_py = '''"""Kaggle submission entry for hybrid agent."""
from hybrid_agent import agent
'''
    (staging / "main.py").write_text(main_py, encoding="utf-8")

    # Patch imports in copied hybrid for flat layout
    hybrid = (staging / "hybrid_agent.py").read_text(encoding="utf-8")
    hybrid = hybrid.replace("from agents.micro_executor import", "from micro_executor import")
    hybrid = hybrid.replace("from pipeline.features import", "from features import")
    hybrid = hybrid.replace("from pipeline.quant.market_bot import", "from market_bot import")
    hybrid = hybrid.replace('ROOT / "data" / "checkpoints" / "bc_policy.pt"', 'Path(__file__).resolve().parent / "bc_policy.pt"')
    # disable model load path that imports pipeline.models unless present
    hybrid = hybrid.replace(
        "from pipeline.models import MacroPolicyNet",
        "MacroPolicyNet = None  # optional; install torch+models for BC",
    )
    (staging / "hybrid_agent.py").write_text(hybrid, encoding="utf-8")

    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in staging.iterdir():
            zf.write(p, arcname=p.name)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
