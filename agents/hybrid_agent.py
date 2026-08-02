"""Hybrid agent: micro executor + v4-aligned market; BC macro off by default.

BC distillation currently underperforms pure agent_v4 (macro noise + sell/buy order).
Enable with USE_BC_MACRO=1 only for experiments.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.micro_executor import (  # noqa: E402
    build_expansion_market,
    execute_units,
    plant_order_for_macro,
)
from agents.sell_orders import build_sell_orders  # noqa: E402

_CKPT = ROOT / "data" / "checkpoints" / "bc_policy.pt"
_MODEL = None
_DEVICE = "cpu"
USE_BC_MACRO = os.environ.get("USE_BC_MACRO", "0") == "1"


def _load_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    try:
        import torch
        from pipeline.models import MacroPolicyNet
    except Exception:
        return None
    if not _CKPT.exists():
        return None
    model = MacroPolicyNet()
    payload = torch.load(_CKPT, map_location=_DEVICE, weights_only=False)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model.load_state_dict(state)
    model.eval()
    _MODEL = model
    return _MODEL


def predict_macro(obs) -> str:
    if not USE_BC_MACRO:
        return "HOLD"
    model = _load_model()
    if model is None:
        return "HOLD"
    try:
        import torch
        from pipeline.features import MACRO_INTENTS, encode_board, encode_global
    except Exception:
        return "HOLD"
    pid = obs["player"]
    me = obs["farms"][pid]
    day = int(obs.get("day", 0))
    board = encode_board(me["tiles"], me.get("farmer", [0, 0]), me.get("hands", []), day)
    glob = encode_global(obs, pid, obs.get("private"))
    with torch.no_grad():
        b = torch.from_numpy(board).unsqueeze(0)
        g = torch.from_numpy(glob).unsqueeze(0)
        macro_logits, _, _ = model(b, g)
        # require confident non-HOLD
        probs = torch.softmax(macro_logits, dim=-1)[0]
        idx = int(probs.argmax().item())
        if float(probs[idx]) < 0.45:
            return "HOLD"
        name = MACRO_INTENTS[idx]
        # HIRE_PUSH early is harmful under current labels
        if name == "HIRE_PUSH" and int(obs.get("day", 0)) < 9:
            return "HOLD"
        return name


def merge_market(sell_orders, expand_orders, max_orders=10):
    """Sell first (v4 order), then expansion buys — same-turn cash matters."""
    out = []
    seen = set()
    for bucket in (sell_orders, expand_orders):
        for o in bucket:
            key = (o[0], o[1] if len(o) > 1 else None)
            if key in seen and o[0] != "HIRE":
                continue
            seen.add(key)
            out.append(o)
            if len(out) >= max_orders:
                return out
    return out


def agent(obs):
    macro = predict_macro(obs)
    plant_order = plant_order_for_macro(macro if USE_BC_MACRO else None, int(obs.get("day", 0)))
    farmer, hands = execute_units(obs, plant_order=plant_order)
    sells = build_sell_orders(obs)
    expand, _ = build_expansion_market(obs, macro=macro if USE_BC_MACRO else None)
    market = merge_market(sells, expand, max_orders=10)
    return {"farmer": farmer, "hands": hands, "market": market}


def agent_fn(obs):
    return agent(obs)
