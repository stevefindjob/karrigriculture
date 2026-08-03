"""Local strong meta opponent for Kaggriculture eval (not for Kaggle submit).

Loads CFG overrides from data/opponent_cadence.json so replay distillation can
harden this opponent without touching submission agent_v5 knobs.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CADENCE_PATH = ROOT / "data" / "opponent_cadence.json"

# Load agent_v5 module from repo root (avoid circular package imports).
_spec = importlib.util.spec_from_file_location("agent_v5_oppbase", ROOT / "agent_v5.py")
_base = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
sys.modules["agent_v5_oppbase"] = _base
_spec.loader.exec_module(_base)


def _load_cadence() -> dict:
    if not CADENCE_PATH.exists():
        return {}
    return json.loads(CADENCE_PATH.read_text(encoding="utf-8"))


def _apply_cadence() -> None:
    cad = _load_cadence()
    overrides = dict(cad.get("cfg_overrides") or {})
    # Meta opponent defaults if JSON missing keys
    overrides.setdefault("max_land", 3)
    overrides.setdefault("land3_day", 99)
    overrides.setdefault("berry_d8", 10)
    overrides.setdefault("berry_d10", 22)
    overrides.setdefault("berry_late", 40)
    overrides.setdefault("max_sell_orders", 6)
    for k, v in overrides.items():
        if k in _base.CFG:
            _base.CFG[k] = v
        else:
            _base.CFG[k] = v


_apply_cadence()


def agent(obs):
    """Match Kaggle agent API; behavior = agent_v5 micro + meta CFG."""
    return _base.agent(obs)
