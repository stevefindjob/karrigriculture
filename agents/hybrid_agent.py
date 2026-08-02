"""Hybrid entrypoint on distill branch.

Default: pure agent_v4 (stable baseline).
Experimental distilled cadence: set USE_DISTILL_CADENCE=1.
Optional BC macro overlay: set USE_BC_MACRO=1 (still weak; off by default).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

USE_DISTILL_CADENCE = os.environ.get("USE_DISTILL_CADENCE", "0") == "1"
USE_BC_MACRO = os.environ.get("USE_BC_MACRO", "0") == "1"


def _v4_agent(obs):
    import importlib.util

    # Prefer incremental v5 when present; fall back to v4.
    for name in ("agent_v5.py", "agent_v4.py"):
        path = ROOT / name
        if path.exists():
            spec = importlib.util.spec_from_file_location(path.stem, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.agent(obs)
    raise FileNotFoundError("no agent_v5/agent_v4")


def _predict_macro(obs) -> str:
    if not USE_BC_MACRO:
        return "HOLD"
    try:
        import torch
        from pipeline.features import MACRO_INTENTS, encode_board, encode_global
        from pipeline.models import MacroPolicyNet
    except Exception:
        return "HOLD"
    ckpt = ROOT / "data" / "checkpoints" / "bc_policy.pt"
    if not ckpt.exists():
        return "HOLD"
    model = MacroPolicyNet()
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model.load_state_dict(state)
    model.eval()
    pid = obs["player"]
    me = obs["farms"][pid]
    day = int(obs.get("day", 0))
    board = encode_board(me["tiles"], me.get("farmer", [0, 0]), me.get("hands", []), day)
    glob = encode_global(obs, pid, obs.get("private"))
    with torch.no_grad():
        logits, _, _ = model(torch.from_numpy(board).unsqueeze(0), torch.from_numpy(glob).unsqueeze(0))
        probs = torch.softmax(logits, dim=-1)[0]
        idx = int(probs.argmax().item())
        if float(probs[idx]) < 0.5:
            return "HOLD"
        name = MACRO_INTENTS[idx]
        if name == "HIRE_PUSH":
            return "HOLD"
        return name


def _distill_agent(obs):
    from agents.micro_executor import (
        build_expansion_market,
        execute_units,
        plant_order_for_macro,
    )
    from agents.sell_orders import build_sell_orders

    macro = _predict_macro(obs)
    plant_order = plant_order_for_macro(macro if USE_BC_MACRO else None, int(obs.get("day", 0)))
    farmer, hands = execute_units(obs, plant_order=plant_order)
    sells = build_sell_orders(obs)
    expand, _ = build_expansion_market(obs, macro=macro if USE_BC_MACRO else None)
    # sell-first merge
    market, seen = [], set()
    for bucket in (sells, expand):
        for o in bucket:
            key = (o[0], o[1] if len(o) > 1 else None)
            if key in seen and o[0] != "HIRE":
                continue
            seen.add(key)
            market.append(o)
            if len(market) >= 10:
                break
        if len(market) >= 10:
            break
    return {"farmer": farmer, "hands": hands, "market": market}


def agent(obs):
    if USE_DISTILL_CADENCE:
        return _distill_agent(obs)
    return _v4_agent(obs)


def agent_fn(obs):
    return agent(obs)


# Back-compat helpers used by train_ppo / older scripts
def predict_macro(obs):
    return _predict_macro(obs)


def merge_market(sell_orders, expand_orders, max_orders=10):
    out, seen = [], set()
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
