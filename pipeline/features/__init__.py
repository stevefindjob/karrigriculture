"""Board channels + global feature vectors for BC / PPO."""
from __future__ import annotations

from typing import Any

import numpy as np

CROPS = ["WHEAT", "CARROT", "TOMATO", "STRAWBERRY", "MELON"]
ANIMALS = ["GOOSE", "COW", "SHEEP"]
PRODUCTS = ["WHEAT", "CARROT", "TOMATO", "STRAWBERRY", "MELON", "EGG", "MILK", "WOOL", "FERTILIZER"]
BASE = {
    "WHEAT": 25,
    "CARROT": 35,
    "TOMATO": 60,
    "STRAWBERRY": 120,
    "MELON": 250,
    "EGG": 50,
    "MILK": 160,
    "WOOL": 200,
    "FERTILIZER": 100,
}

# Channel layout (C, H, W)
# 0-4 crop one-hot, 5 need_water, 6 dying, 7 weed, 8 pasture, 9 coop,
# 10-12 animal one-hot, 13 fert_need, 14 unit, 15 locked
N_BOARD_CH = 16
BOARD = 10

UNIT_OPS = [
    "PASS",
    "NORTH",
    "SOUTH",
    "EAST",
    "WEST",
    "WATER",
    "HARVEST",
    "PLANT",
    "FEED",
    "CARE",
    "COLLECT_FERTILIZER",
    "FERTILIZE",
    "DIG",
    "BUILD_PASTURE",
    "BUILD_COOP",
    "PICKUP",
    "DROP",
    "PLACE",
    "OTHER",
]
OP2ID = {op: i for i, op in enumerate(UNIT_OPS)}

# Macro intents
MACRO_INTENTS = [
    "HOLD",  # no special expansion
    "EXPAND_BERRY",
    "EXPAND_MELON",
    "EXPAND_WHEAT",
    "EXPAND_COW",
    "EXPAND_SHEEP",
    "BUY_LAND",
    "HIRE_PUSH",
    "SELL_AGGRESSIVE",
    "SELL_CONSERVATIVE",
]
MACRO2ID = {m: i for i, m in enumerate(MACRO_INTENTS)}


def encode_board(tiles: list, farmer, hands, day: int) -> np.ndarray:
    """Return float32 array (C, H, W)."""
    h = len(tiles)
    w = len(tiles[0]) if h else BOARD
    x = np.zeros((N_BOARD_CH, h, w), dtype=np.float32)
    for y, row in enumerate(tiles):
        for xi, t in enumerate(row):
            if t == "LOCKED":
                x[15, y, xi] = 1.0
                continue
            if t is None:
                continue
            if not isinstance(t, dict):
                continue
            kind = t.get("kind")
            if kind == "WEED":
                x[7, y, xi] = 1.0
            elif kind == "PLANT":
                crop = t.get("crop")
                if crop in CROPS:
                    x[CROPS.index(crop), y, xi] = 1.0
                if not t.get("watered_today", False):
                    x[5, y, xi] = 1.0
                    if t.get("consecutive_unwatered", 0) >= 1:
                        x[6, y, xi] = 1.0
                if t.get("fertilized_until_day", -1) < day and crop in ("MELON", "STRAWBERRY"):
                    x[13, y, xi] = 1.0
            elif kind == "PASTURE":
                x[8, y, xi] = 1.0
                a = t.get("animal")
                if a in ANIMALS:
                    x[10 + ANIMALS.index(a), y, xi] = 1.0
                if a and not t.get("fed_today", False):
                    x[6, y, xi] = 1.0
            elif kind == "COOP":
                x[9, y, xi] = 1.0
                a = t.get("animal")
                if a in ANIMALS:
                    x[10 + ANIMALS.index(a), y, xi] = 1.0
                if a and not t.get("fed_today", False):
                    x[6, y, xi] = 1.0
    # units
    positions = [tuple(farmer)] + [tuple(p) for p in (hands or [])]
    for px, py in positions:
        if 0 <= py < h and 0 <= px < w:
            x[14, py, px] = 1.0
    return x


def encode_global(obs: dict, pid: int, private: dict | None = None) -> np.ndarray:
    me = obs["farms"][pid]
    day = float(obs.get("day", 0)) / 29.0
    hour = float(obs.get("hour", 0)) / 23.0
    money = float(me.get("money", 0)) / 20000.0
    unlocked = len(me.get("unlocked_quadrants", ["NW"])) / 4.0
    hires = float(me.get("hires_today", 0)) / 20.0
    n_hands = float(len(me.get("hands", []))) / 20.0
    prices = obs.get("market", {}).get("prices", {})
    inv = obs.get("market", {}).get("inventory", {})
    price_feats = []
    for p in PRODUCTS:
        base = BASE.get(p, 50)
        price_feats.append(float(prices.get(p, base)) / max(base, 1))
        price_feats.append(float(inv.get(p, 10000)) / 10000.0)
    private = private or obs.get("private") or {}
    shed = private.get("shed", {}) or {}
    seeds = private.get("seeds", {}) or {}
    shed_feats = [float(shed.get(p, 0)) / 50.0 for p in PRODUCTS]
    seed_feats = [float(seeds.get(c, 0)) / 20.0 for c in CROPS]
    # board counts
    tiles = me["tiles"]
    crop_c = [0] * len(CROPS)
    anim_c = [0] * len(ANIMALS)
    for row in tiles:
        for t in row:
            if isinstance(t, dict):
                if t.get("kind") == "PLANT" and t.get("crop") in CROPS:
                    crop_c[CROPS.index(t["crop"])] += 1
                if t.get("animal") in ANIMALS:
                    anim_c[ANIMALS.index(t["animal"])] += 1
    crop_feats = [c / 50.0 for c in crop_c]
    anim_feats = [a / 20.0 for a in anim_c]
    shops = len(obs.get("town", {}).get("unlocked_shops", []) or []) / 8.0
    vec = [day, hour, money, unlocked, hires, n_hands, shops] + price_feats + shed_feats + seed_feats + crop_feats + anim_feats
    return np.asarray(vec, dtype=np.float32)


GLOBAL_DIM = 7 + 2 * len(PRODUCTS) + len(PRODUCTS) + len(CROPS) + len(CROPS) + len(ANIMALS)


def unit_op_id(action: list | None) -> int:
    if not action or not isinstance(action, list) or not action:
        return OP2ID["PASS"]
    op = action[0]
    return OP2ID.get(op, OP2ID["OTHER"])


def infer_macro_intent(action: dict | None, day: int) -> int:
    """Heuristic macro label from market orders."""
    if not action or not isinstance(action, dict):
        return MACRO2ID["HOLD"]
    market = action.get("market") or []
    sell_n = 0
    for m in market:
        if not isinstance(m, list) or not m:
            continue
        op = m[0]
        if op == "BUY_LAND":
            return MACRO2ID["BUY_LAND"]
        if op == "HIRE":
            return MACRO2ID["HIRE_PUSH"]
        if op == "BUY_SEED" and len(m) > 1:
            crop = m[1]
            if crop == "STRAWBERRY":
                return MACRO2ID["EXPAND_BERRY"]
            if crop == "MELON":
                return MACRO2ID["EXPAND_MELON"]
            if crop == "WHEAT":
                return MACRO2ID["EXPAND_WHEAT"]
        if op == "BUY_ANIMAL" and len(m) > 1:
            if m[1] == "COW":
                return MACRO2ID["EXPAND_COW"]
            if m[1] == "SHEEP":
                return MACRO2ID["EXPAND_SHEEP"]
        if op == "SELL":
            sell_n += int(m[2]) if len(m) > 2 else 1
    if sell_n >= 8 or day >= 25:
        return MACRO2ID["SELL_AGGRESSIVE"]
    if sell_n > 0:
        return MACRO2ID["SELL_CONSERVATIVE"]
    return MACRO2ID["HOLD"]


def pack_sample(board: np.ndarray, glob: np.ndarray, unit_ids: list[int], macro_id: int) -> dict[str, Any]:
    # Pad / truncate to max 14 units (farmer + 13 hands)
    max_u = 14
    u = (unit_ids + [OP2ID["PASS"]] * max_u)[:max_u]
    mask = [1.0] * min(len(unit_ids), max_u) + [0.0] * max(0, max_u - len(unit_ids))
    return {
        "board": board.astype(np.float32),
        "global": glob.astype(np.float32),
        "unit_actions": np.asarray(u, dtype=np.int64),
        "unit_mask": np.asarray(mask, dtype=np.float32),
        "macro": np.int64(macro_id),
    }
