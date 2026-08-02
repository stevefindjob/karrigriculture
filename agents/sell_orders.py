"""Build v4-aligned sell orders (sell-first so same-turn buys can use cash)."""
from __future__ import annotations

BASE = {
    "WHEAT": 25, "CARROT": 35, "TOMATO": 60, "STRAWBERRY": 120,
    "MELON": 250, "EGG": 50, "MILK": 160, "WOOL": 200, "FERTILIZER": 100,
}


def build_sell_orders(obs, pid: int | None = None):
    if pid is None:
        pid = obs["player"]
    me = obs["farms"][pid]
    private = obs["private"]
    day = int(obs.get("day", 0))
    prices = obs.get("market", {}).get("prices", {})
    shed = dict(private.get("shed", {}) or {})

    n_animals = 0
    melons = berries = 0
    for row in me["tiles"]:
        for t in row:
            if isinstance(t, dict):
                if t.get("animal"):
                    n_animals += 1
                if t.get("kind") == "PLANT":
                    if t.get("crop") == "MELON":
                        melons += 1
                    elif t.get("crop") == "STRAWBERRY":
                        berries += 1

    market = []
    for item, qty in list(shed.items()):
        if qty <= 0 or item in ("GOOSE", "COW", "SHEEP"):
            continue
        if item == "WHEAT":
            qty -= max(12, n_animals * 2 + 4)
            if qty <= 0:
                continue
        p = prices.get(item, BASE.get(item, 1))
        b = BASE.get(item, 50)
        if item == "FERTILIZER":
            keep = 4 if (melons + berries) > 0 and day < 22 else 0
            if qty > keep:
                market.append(["SELL", "FERTILIZER", qty - keep])
            continue
        if item in ("MILK", "WOOL"):
            market.append(["SELL", item, qty])
            continue
        if item in ("MELON", "STRAWBERRY"):
            if p >= int(b * 0.4) or day >= 25 or qty > 8:
                sell_n = qty if day >= 25 or p >= int(b * 0.6) else min(3, qty)
                market.append(["SELL", item, sell_n])
        elif p >= max(2, int(b * 0.3)) or qty > 15 or day >= 25:
            market.append(["SELL", item, qty])
    return market
