"""Generate a local synthetic replay via kaggle_environments for pipeline smoke tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kaggle_environments import make


def main():
    out = ROOT / "data" / "replays"
    out.mkdir(parents=True, exist_ok=True)
    # Short episode for speed: still full 720 by default; use configuration episodeSteps if supported
    env = make("kaggriculture", debug=False, configuration={"seed": 0, "episodeSteps": 48})
    import importlib.util

    spec = importlib.util.spec_from_file_location("agent_v4", ROOT / "agent_v4.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    env.run([mod.agent, "starter"])
    path = out / "synthetic_0.json"
    path.write_text(json.dumps(env.toJSON()), encoding="utf-8")
    print(f"wrote {path} steps={len(env.steps)}")


if __name__ == "__main__":
    main()
