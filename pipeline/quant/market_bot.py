"""Long-only spot trading bot for Kaggriculture market orders."""
from __future__ import annotations

from typing import Any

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
I0 = 10000
PREMIUM = {"STRAWBERRY", "MELON", "MILK", "WOOL"}


def _rel_price(item: str, prices: dict) -> float:
    b = BASE.get(item, 50)
    return float(prices.get(item, b)) / max(b, 1)


def _inv_gap(item: str, inventory: dict) -> float:
    return (float(inventory.get(item, I0)) - I0) / I0


def market_orders(
    obs: dict,
    pid: int,
    private: dict,
    style: str = "balanced",
    max_orders: int = 10,
) -> list[list[Any]]:
    """Generate SELL / selective BUY_PRODUCT orders.

    style: aggressive | balanced | conservative | hoard
    """
    me = obs["farms"][pid]
    day = int(obs.get("day", 0))
    money = float(me["money"])
    prices = obs.get("market", {}).get("prices", {})
    inventory = obs.get("market", {}).get("inventory", {})
    shed = dict(private.get("shed", {}) or {})
    seeds = dict(private.get("seeds", {}) or {})

    # count animals for wheat reserve
    n_animals = 0
    berries = melons = 0
    for row in me["tiles"]:
        for t in row:
            if isinstance(t, dict):
                if t.get("animal"):
                    n_animals += 1
                if t.get("kind") == "PLANT":
                    if t.get("crop") == "STRAWBERRY":
                        berries += 1
                    elif t.get("crop") == "MELON":
                        melons += 1

    orders: list[list[Any]] = []

    # Sell logic
    for item, qty in list(shed.items()):
        if qty <= 0 or item in ("GOOSE", "COW", "SHEEP"):
            continue
        if item == "WHEAT":
            keep = max(12, n_animals * 2 + 4)
            if style == "hoard":
                keep = max(keep, 20)
            qty = qty - keep
            if qty <= 0:
                continue
        if item == "FERTILIZER":
            keep = 4 if (melons + berries) > 0 and day < 22 else 0
            if style == "hoard":
                keep = max(keep, 6)
            if qty > keep:
                orders.append(["SELL", "FERTILIZER", qty - keep])
            continue

        rel = _rel_price(item, prices)
        gap = _inv_gap(item, inventory)
        floorish = float(prices.get(item, 1)) <= 2

        if item in ("MILK", "WOOL"):
            if style == "conservative" and rel < 0.45 and day < 25:
                continue
            orders.append(["SELL", item, qty])
            continue

        if item in PREMIUM:
            # avoid dumping into floor unless late
            if floorish and day < 25 and style != "aggressive":
                continue
            thr = 0.35 if style == "aggressive" else (0.55 if style == "conservative" else 0.4)
            if rel >= thr or day >= 25 or qty > 8 or gap < -0.02:
                sell_n = qty if day >= 25 or rel >= thr + 0.15 or style == "aggressive" else min(3, qty)
                if sell_n > 0:
                    orders.append(["SELL", item, sell_n])
            continue

        thr = 0.25 if style == "aggressive" else 0.3
        if rel >= thr or qty > 15 or day >= 25 or gap < -0.03:
            orders.append(["SELL", item, qty])

    # Opportunistic wheat/fertilizer buy when scarce (price elevated, inventory drained)
    need_wheat = max(n_animals + 2, 8)
    have_w = int(shed.get("WHEAT", 0))
    wp = float(prices.get("WHEAT", 25))
    if have_w < need_wheat and money > wp * (need_wheat - have_w) + 40:
        if _rel_price("WHEAT", prices) < 1.8 or day == 0:
            orders.append(["BUY_PRODUCT", "WHEAT", need_wheat - have_w])

    # Late-game: force liquidate remaining sellables if aggressive/balanced
    if day >= 27 and style != "hoard":
        for item, qty in list(shed.items()):
            if qty > 0 and item not in ("GOOSE", "COW", "SHEEP", "WHEAT"):
                # may duplicate; trim later
                orders.append(["SELL", item, qty])

    # Deduplicate by keeping last order per (op,item)
    merged: dict[tuple, list] = {}
    for o in orders:
        key = (o[0], o[1] if len(o) > 1 else None)
        merged[key] = o
    out = list(merged.values())[:max_orders]
    return out


def style_from_macro(macro_name: str) -> str:
    if macro_name == "SELL_AGGRESSIVE":
        return "aggressive"
    if macro_name == "SELL_CONSERVATIVE":
        return "conservative"
    if macro_name in ("EXPAND_BERRY", "EXPAND_MELON", "EXPAND_COW", "EXPAND_SHEEP"):
        return "hoard"
    return "balanced"
