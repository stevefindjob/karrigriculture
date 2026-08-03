"""Kaggriculture v5 — 100k base (a52269f) + meta align (sheep/wheat/wall; land4 kept for gate)."""
from __future__ import annotations

from collections import deque

# Sweepable knobs (pipeline/sweep_v5.py mutates this dict).
CFG = {
    "cow_mid": 6,          # legacy; ramp table below is primary
    "cow_late": 8,
    "cow_late_day": 12,
    "cow_offset": 0,       # sweep ±1 on ramp cows
    "sheep_mid": 4,
    "sheep_late": 6,
    "sheep_offset": 0,
    "land1_day": 8,
    "land1_money": 1100,
    "land2_day": 9,
    "land2_money": 2100,
    "land3_day": 11,
    "land3_money": 4500,
    # max_land=3 fails local mean (~81k); keep 4 for gate. Meta still prefers 3.
    "max_land": 4,
    "hire_early": 5,       # sweep berry-hire best
    "hire_mid_early": 7,   # day 7-8
    "hire_mid": 11,        # day < 11
    "hire_late": 12,       # land-stock best
    "berry_d8": 4,         # sweep: slower early berry wall
    "berry_d10": 20,
    "berry_d12": 38,
    "berry_late": 38,      # land-stock best
    "max_sell_orders": 6,
    "melon_mid_cap": 10,
}

SEED_COST = {"WHEAT": 10, "CARROT": 20, "TOMATO": 50, "STRAWBERRY": 100, "MELON": 80}
FIRST_YIELD = {"WHEAT": 2, "CARROT": 2, "TOMATO": 8, "STRAWBERRY": 10, "MELON": 10}
MAX_YIELD_DAY = {"WHEAT": 4, "CARROT": 3, "MELON": 12}
ONGOING = {"TOMATO", "STRAWBERRY"}
DIRS = [("NORTH", 0, -1), ("SOUTH", 0, 1), ("WEST", -1, 0), ("EAST", 1, 0)]
FIB = [1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89]
LAND = [1000, 2000, 4000]
BASE = {
    "WHEAT": 25, "CARROT": 35, "TOMATO": 60, "STRAWBERRY": 120,
    "MELON": 250, "EGG": 50, "MILK": 160, "WOOL": 200, "FERTILIZER": 100,
}


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def shed_tiles(board):
    h = board // 2
    return [(h - 1, h - 1), (h, h - 1), (h - 1, h), (h, h)]


def bfs_step(sx, sy, goals, tiles):
    goals = {tuple(g) for g in goals}
    if (sx, sy) in goals:
        return None
    h, w = len(tiles), len(tiles[0])
    q = deque([(sx, sy)])
    prev, seen = {}, {(sx, sy)}
    while q:
        x, y = q.popleft()
        for name, dx, dy in DIRS:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < w and 0 <= ny < h) or (nx, ny) in seen:
                continue
            if tiles[ny][nx] == "LOCKED":
                continue
            seen.add((nx, ny))
            prev[(nx, ny)] = ((x, y), name)
            if (nx, ny) in goals:
                cur, first = (nx, ny), None
                while cur != (sx, sy):
                    p, d = prev[cur]
                    first = d
                    cur = p
                return first
            q.append((nx, ny))
    return "PASS"


def scan(tiles, day):
    empty, dying, need_water, harvest, weeds = [], [], [], [], []
    animals, empty_pasture, fert_tiles, fert_need = [], [], [], []
    unfed, uncared, counts, animal_counts = [], [], {}, {}
    for y, row in enumerate(tiles):
        for x, t in enumerate(row):
            pos = (x, y)
            if t is None:
                empty.append(pos)
            elif not isinstance(t, dict):
                continue
            elif t.get("kind") == "WEED":
                weeds.append(pos)
            elif t.get("kind") == "PLANT":
                crop = t["crop"]
                counts[crop] = counts.get(crop, 0) + 1
                if not t.get("watered_today", False):
                    (dying if t.get("consecutive_unwatered", 0) >= 1 else need_water).append(pos)
                yu = t.get("yield_units", 0)
                age = day - t.get("planted_day", day)
                if yu > 0 and age >= FIRST_YIELD.get(crop, 99):
                    if crop in ONGOING or age >= MAX_YIELD_DAY.get(crop, 99) or day >= 27:
                        harvest.append(pos)
                if t.get("fertilized_until_day", -1) < day and crop in ("MELON", "STRAWBERRY"):
                    fert_need.append(pos)
            elif t.get("kind") == "PASTURE":
                if t.get("animal"):
                    animals.append(pos)
                    a = t["animal"]
                    animal_counts[a] = animal_counts.get(a, 0) + 1
                    if not t.get("fed_today", False):
                        unfed.append(pos)
                        # do NOT put animals in dying — that steals farm water pathing
                    elif not t.get("cared_today", False):
                        uncared.append(pos)
                    if t.get("yield_units", 0) > 0:
                        harvest.append(pos)
                    if t.get("fertilizer_available", False):
                        fert_tiles.append(pos)
                else:
                    empty_pasture.append(pos)
            elif t.get("kind") == "COOP" and t.get("animal"):
                animals.append(pos)
                animal_counts[t["animal"]] = animal_counts.get(t["animal"], 0) + 1
                if not t.get("fed_today", False):
                    unfed.append(pos)
                elif not t.get("cared_today", False):
                    uncared.append(pos)
                if t.get("yield_units", 0) > 0:
                    harvest.append(pos)
                if t.get("fertilizer_available", False):
                    fert_tiles.append(pos)
    return (
        empty, dying, need_water, harvest, weeds, animals,
        empty_pasture, fert_tiles, fert_need, unfed, uncared, counts, animal_counts,
    )


def nearest(pos, goals, reserved):
    best, bd = None, 10**9
    for g in goals:
        if g in reserved:
            continue
        d = manhattan(pos, g)
        if d < bd:
            best, bd = g, d
    return best


def move_or_act(pos, target, tiles, reserved):
    if target is None:
        return ["PASS"]
    reserved.add(target)
    if pos == target:
        return ["PASS"]
    step = bfs_step(pos[0], pos[1], [target], tiles)
    return [step] if step and step != "PASS" else ["PASS"]


def agent(obs):
    player = obs["player"]
    me = obs["farms"][player]
    private = obs["private"]
    day = int(obs.get("day", 0))
    hour = int(obs.get("hour", 0))
    money = float(me["money"])
    tiles = me["tiles"]
    shed_list = shed_tiles(len(tiles))
    shed_pos = set(shed_list)
    prices = obs.get("market", {}).get("prices", {})
    seeds = dict(private.get("seeds", {}))
    shed = dict(private.get("shed", {}))
    unlocked = len(me.get("unlocked_quadrants", ["NW"]))
    hires_today = int(me.get("hires_today", 0))
    hands = me.get("hands", [])

    (
        empty, dying, need_water, harvest, weeds, animals,
        empty_pasture, fert_tiles, fert_need, unfed, uncared, counts, animal_counts,
    ) = scan(tiles, day)

    n_animals = len(animals)
    cows_board = animal_counts.get("COW", 0)
    sheep_board = animal_counts.get("SHEEP", 0)
    cows_shed = int(shed.get("COW", 0))
    sheep_shed = int(shed.get("SHEEP", 0))
    melons = counts.get("MELON", 0)
    berries = counts.get("STRAWBERRY", 0)
    wheat_n = counts.get("WHEAT", 0)
    n_plants = sum(counts.values())
    market = []
    sells = []

    # ---------- SELL (cap SKUs so hire/land keep market slots) ----------
    herd_pending = n_animals + cows_shed + sheep_shed
    for item, qty in list(shed.items()):
        if qty <= 0 or item in ("GOOSE", "COW", "SHEEP"):
            continue
        if item == "WHEAT":
            reserve = max(12, herd_pending + 4)
            if unfed:
                reserve = max(reserve, herd_pending + len(unfed) + 2)
            qty -= reserve
            if qty <= 0:
                continue
        p = prices.get(item, BASE.get(item, 1))
        b = BASE.get(item, 50)
        if item == "FERTILIZER":
            keep = 4 if (melons + berries) > 0 and day < 22 else 0
            if qty > keep:
                sells.append(["SELL", "FERTILIZER", qty - keep])
            continue
        if item in ("MILK", "WOOL"):
            sells.append(["SELL", item, qty])
            continue
        if item == "WHEAT":
            if qty >= 3 and (p >= int(b * 0.9) or qty >= 8 or day >= 10):
                sells.append(["SELL", "WHEAT", qty])
            continue
        if item in ("MELON", "STRAWBERRY"):
            # Wall monetize: freer berry dump once wall is up
            if item == "STRAWBERRY" and berries >= 32 and qty > 0 and p >= int(b * 0.3):
                sells.append(["SELL", item, qty])
                continue
            if p >= int(b * 0.4) or day >= 25 or qty > 8:
                sell_n = qty if day >= 25 or p >= int(b * 0.6) or berries >= 32 else min(3, qty)
                sells.append(["SELL", item, sell_n])
        elif p >= max(2, int(b * 0.3)) or qty > 15 or day >= 25:
            sells.append(["SELL", item, qty])
    market.extend(sells[: int(CFG.get("max_sell_orders", 6))])

    backlog = cows_shed + sheep_shed

    # ---------- LAND then HIRE ----------
    if day < 7:
        target_hands = CFG["hire_early"]
    elif day < 9:
        target_hands = CFG.get("hire_mid_early", 7)
    elif day < 11:
        target_hands = CFG["hire_mid"]
    else:
        target_hands = CFG["hire_late"]

    max_land = int(CFG.get("max_land", 3))
    # Early-cash: don't land-expand into bankruptcy (keep seed/sheep float)
    land_keep = 80 if day <= 10 else 40
    if unlocked == 1 and unlocked < max_land and day >= CFG["land1_day"] and money >= CFG["land1_money"] + land_keep and len(market) < 10:
        if len(empty) <= 8 or money >= 1800 or berries + seeds.get("STRAWBERRY", 0) >= 5:
            market.append(["BUY_LAND"])
            money -= 1000
            unlocked += 1
    if unlocked == 2 and unlocked < max_land and day >= CFG["land2_day"] and money >= CFG["land2_money"] + land_keep and len(market) < 10:
        # Prefer sheep float over 3rd land if still sheep-starved
        sheep_ok = (sheep_board + sheep_shed) >= 2 or day >= 12 or money >= CFG["land2_money"] + 600
        if sheep_ok and (len(empty) <= 10 or berries >= 12 or money >= 3000):
            market.append(["BUY_LAND"])
            money -= 2000
            unlocked += 1
    if (
        unlocked == 3
        and unlocked < max_land
        and day >= CFG["land3_day"]
        and money >= CFG["land3_money"] + 200
        and (sheep_board + sheep_shed) >= 4
        and berries >= 30
        and len(market) < 10
    ):
        market.append(["BUY_LAND"])
        money -= 4000
        unlocked += 1

    # Hire by live headcount (avoid FIB re-burn when already staffed)
    n_hands = len(hands)
    hire_keep = 25 if day <= 8 else 15
    while n_hands < target_hands and len(market) < 7:
        cost = FIB[min(hires_today, len(FIB) - 1)]
        if money < cost + hire_keep:
            break
        market.append(["HIRE"])
        money -= cost
        hires_today += 1
        n_hands += 1

    # ---------- DAY0 opening buy (4C + melon/wheat; sheep from day5) ----------
    if day == 0 and hour <= 2:
        if seeds.get("MELON", 0) < 9 and money >= 80 and len(market) < 10:
            n = min(9 - seeds.get("MELON", 0), int(money // 80))
            if n > 0:
                market.append(["BUY_SEED", "MELON", n])
                money -= 80 * n
                seeds["MELON"] = seeds.get("MELON", 0) + n
        if seeds.get("WHEAT", 0) < 16 and money >= 10 and len(market) < 10:
            n = min(16 - seeds.get("WHEAT", 0), int(money // 10))
            if n > 0:
                market.append(["BUY_SEED", "WHEAT", n])
                money -= 10 * n
                seeds["WHEAT"] = seeds.get("WHEAT", 0) + n
        have_cows = cows_board + cows_shed
        for inv in private.get("inventories", []):
            have_cows += int(inv.get("COW", 0))
        if have_cows < 4 and money >= 400 and len(market) < 10:
            n = min(4 - have_cows, int(money // 400))
            if n > 0:
                market.append(["BUY_ANIMAL", "COW", n])
                money -= 400 * n
                cows_shed += n
                backlog = cows_shed + sheep_shed

    # wheat feed + light trade buffer once midgame cash returns
    need_wheat = max(n_animals + 4, 12 if day == 0 else n_animals + 2)
    if day >= 10 and money >= 500 and not unfed:
        need_wheat = max(need_wheat, min(22, n_animals + 8))
    if shed.get("WHEAT", 0) < need_wheat and (n_animals > 0 or cows_shed > 0 or sheep_shed > 0 or day == 0) and len(market) < 10:
        buy_n = need_wheat - shed.get("WHEAT", 0)
        wp = max(1, int(prices.get("WHEAT", 25)))
        if money > wp * buy_n + 30:
            buy_n = min(buy_n, 14, int((money - 30) // wp))
            if buy_n > 0:
                market.append(["BUY_PRODUCT", "WHEAT", buy_n])
                money -= wp * buy_n
                shed["WHEAT"] = shed.get("WHEAT", 0) + buy_n

    # ---------- Strawberry wall + livestock ----------
    held_c = sum(int(inv.get("COW", 0)) for inv in private.get("inventories", []))
    held_s = sum(int(inv.get("SHEEP", 0)) for inv in private.get("inventories", []))
    total_c = cows_board + cows_shed + held_c
    total_s = sheep_board + sheep_shed + held_s

    if 5 <= day <= 22:
        if day < 8:
            want_b = CFG["berry_d8"]
        elif day < 10:
            want_b = CFG["berry_d10"]
        elif day < 12:
            want_b = CFG["berry_d12"]
        else:
            want_b = CFG["berry_late"]

        have_b = berries + seeds.get("STRAWBERRY", 0)
        wall_done = berries >= int(CFG.get("berry_late", 38))
        # Wall first — never starve berry buys for sheep until seeds are on track
        if not wall_done and have_b < want_b and money >= 100 and len(empty) > 0 and len(market) < 10:
            n = min(want_b - have_b, 12, int(money // 100))
            if n > 0:
                market.append(["BUY_SEED", "STRAWBERRY", n])
                money -= 100 * n
                seeds["STRAWBERRY"] = seeds.get("STRAWBERRY", 0) + n
                have_b += n

        if day < 5:
            want_cows, want_sheep = 4, 1
        elif day < 8:
            want_cows, want_sheep = 6, 2
        elif day < 10:
            want_cows, want_sheep = 8, 6
        else:
            want_cows, want_sheep = 8, 6
        want_cows = min(8, want_cows + int(CFG.get("cow_offset", 0)))
        want_sheep = min(6, want_sheep + int(CFG.get("sheep_offset", 0)))
        space_ok = len(empty) + len(empty_pasture) > 1

        # Sheep burst: count shed+held; allow small backlog; sheep before cows
        can_sheep = have_b >= 4 or day >= 8 or (day >= 5 and money >= 700)
        sheep_n = 1
        if can_sheep and 8 <= day <= 12 and total_s < want_sheep and money >= 1050:
            sheep_n = min(want_sheep - total_s, 2)
        if (
            can_sheep
            and total_s < want_sheep
            and money >= 500 * sheep_n + 50
            and space_ok
            and hour <= 18
            and backlog <= 2
            and len(market) < 10
        ):
            market.append(["BUY_ANIMAL", "SHEEP", sheep_n])
            money -= 500 * sheep_n
            sheep_shed += sheep_n
            total_s += sheep_n
            backlog = cows_shed + sheep_shed

        if (
            total_c < want_cows
            and money >= 500
            and space_ok
            and hour <= 14
            and backlog <= 1
            and len(market) < 10
        ):
            market.append(["BUY_ANIMAL", "COW", 1])
            money -= 400
            cows_shed += 1
            backlog = cows_shed + sheep_shed

        # Melon park through midgame; stop seed spam once wall done + melons ok
        melon_cap = int(CFG.get("melon_mid_cap", 10))
        melon_have = melons + seeds.get("MELON", 0)
        if day <= 22 and melon_have < melon_cap and money >= 160 and len(market) < 10:
            if wall_done and melon_have >= 6:
                pass  # wall monetize: stop invalid seed buys
            else:
                n = min(2, melon_cap - melon_have, int((money - 40) // 80))
                if n > 0:
                    market.append(["BUY_SEED", "MELON", n])
                    money -= 80 * n
                    seeds["MELON"] = seeds.get("MELON", 0) + n

    if seeds.get("WHEAT", 0) < 3 and money > 60 and day < 24 and len(market) < 10:
        n = min(4, max(1, int(money // 10) // 3))
        market.append(["BUY_SEED", "WHEAT", n])
        seeds["WHEAT"] = seeds.get("WHEAT", 0) + n
        money -= 10 * n

    market = market[:10]

    # plant order
    if day <= 4:
        plant_order = ("MELON", "WHEAT", "STRAWBERRY")
    elif day <= 20:
        plant_order = ("STRAWBERRY", "MELON", "WHEAT")
    else:
        plant_order = ("STRAWBERRY", "WHEAT", "MELON")

    positions = [tuple(me["farmer"])] + [tuple(p) for p in hands]
    inventories = list(private.get("inventories", [{}]))
    while len(inventories) < len(positions):
        inventories.append({})

    reserved = set()
    seed_budget = {c: int(seeds.get(c, 0)) for c in SEED_COST}
    # mutable shed counts for planning pickups this turn
    plan_cows_shed = cows_shed
    plan_sheep_shed = sheep_shed
    plan_wheat_shed = int(shed.get("WHEAT", 0))

    n_units = len(positions)
    # Role split: first K units = livestock specialists; rest = farm
    if day == 0 and cows_board < 4:
        n_live = min(3, max(2, n_units // 3))
    elif backlog > 0 or unfed or uncared or fert_tiles:
        n_live = min(n_units, max(3, (n_animals + backlog + 2) // 2))
    else:
        n_live = min(2, n_units)
    if day == 0 and n_plants < 15:
        n_live = min(n_live, max(1, n_units - 3))

    live_ids = set(range(n_live))
    actions = [None] * n_units

    # Animal roster queues (forced order FEED → CARE → COLLECT → HARVEST)
    roster_feed = list(unfed)
    roster_care = list(uncared)
    roster_collect = list(fert_tiles)
    roster_harvest_anim = [
        p for p in harvest
        if isinstance(tiles[p[1]][p[0]], dict) and tiles[p[1]][p[0]].get("animal")
    ]

    def claim_from(lst):
        for g in lst:
            if g not in reserved:
                reserved.add(g)
                return g
        return None

    for i, pos in enumerate(positions):
        x, y = pos
        tile = tiles[y][x]
        inv = inventories[i]
        is_live = i in live_ids
        holding_animal = inv.get("COW", 0) + inv.get("SHEEP", 0) > 0

        # ===== On-tile resolution =====
        if isinstance(tile, dict) and tile.get("kind") == "PLANT":
            if not tile.get("watered_today", False):
                actions[i] = ["WATER"]
                reserved.add(pos)
                continue
            age = day - tile.get("planted_day", day)
            crop_t = tile["crop"]
            if tile.get("yield_units", 0) > 0 and age >= FIRST_YIELD.get(crop_t, 99):
                if crop_t in ONGOING or age >= MAX_YIELD_DAY.get(crop_t, 99) or day >= 27:
                    actions[i] = ["HARVEST"]
                    reserved.add(pos)
                    continue
            if (
                inv.get("FERTILIZER", 0) > 0
                and tile.get("fertilized_until_day", -1) < day
                and crop_t in ("MELON", "STRAWBERRY")
            ):
                actions[i] = ["FERTILIZE"]
                continue

        if isinstance(tile, dict) and tile.get("kind") == "WEED":
            actions[i] = ["DIG"]
            reserved.add(pos)
            continue

        if isinstance(tile, dict) and tile.get("kind") == "PASTURE":
            if tile.get("animal"):
                if inv.get("WHEAT", 0) > 0 and not tile.get("fed_today", False):
                    actions[i] = ["FEED"]
                    reserved.add(pos)
                    continue
                if tile.get("fed_today", False) and not tile.get("cared_today", False):
                    actions[i] = ["CARE"]
                    continue
                if tile.get("fertilizer_available", False):
                    actions[i] = ["COLLECT_FERTILIZER"]
                    continue
                if tile.get("yield_units", 0) > 0:
                    actions[i] = ["HARVEST"]
                    continue
            else:
                if inv.get("COW", 0) > 0:
                    actions[i] = ["PLACE", "COW"]
                    continue
                if inv.get("SHEEP", 0) > 0:
                    actions[i] = ["PLACE", "SHEEP"]
                    continue

        # ===== Livestock specialist pipeline =====
        if is_live or holding_animal:
            # Build/place ASAP when holding animal
            if tile is None and holding_animal and hour <= 21:
                actions[i] = ["BUILD_PASTURE"]
                continue
            if holding_animal:
                tgt = nearest(pos, empty_pasture, reserved) or nearest(pos, empty, reserved)
                actions[i] = move_or_act(pos, tgt, tiles, reserved)
                continue

            # Shed pickup for animals / wheat
            if pos in shed_pos:
                # If nothing left to feed, place shed animals instead of hauling more wheat
                if not roster_feed and plan_cows_shed > 0 and inv.get("COW", 0) == 0:
                    plan_cows_shed -= 1
                    actions[i] = ["PICKUP", "COW", 1]
                    continue
                if not roster_feed and plan_sheep_shed > 0 and inv.get("SHEEP", 0) == 0:
                    plan_sheep_shed -= 1
                    actions[i] = ["PICKUP", "SHEEP", 1]
                    continue
                if inv.get("WHEAT", 0) == 0 and plan_wheat_shed > 0 and (roster_feed or n_animals):
                    n = min(4, plan_wheat_shed)
                    plan_wheat_shed -= n
                    actions[i] = ["PICKUP", "WHEAT", n]
                    continue
                if plan_cows_shed > 0 and inv.get("COW", 0) == 0:
                    plan_cows_shed -= 1
                    actions[i] = ["PICKUP", "COW", 1]
                    continue
                if plan_sheep_shed > 0 and inv.get("SHEEP", 0) == 0:
                    plan_sheep_shed -= 1
                    actions[i] = ["PICKUP", "SHEEP", 1]
                    continue
                goods = sum(inv.get(k, 0) for k in ("MILK", "WOOL", "STRAWBERRY", "MELON", "FERTILIZER"))
                berry_c = int(inv.get("STRAWBERRY", 0)) + int(inv.get("MELON", 0))
                if goods >= 2 or (berry_c >= 1 and berries >= 30):
                    actions[i] = ["DROP"]
                    continue

            # Forced animal roster
            if inv.get("WHEAT", 0) > 0 and roster_feed:
                tgt = claim_from(roster_feed)
                if tgt is not None:
                    actions[i] = ["FEED"] if pos == tgt else move_or_act(pos, tgt, tiles, reserved)
                    continue
            if roster_care:
                tgt = claim_from(roster_care)
                if tgt is not None:
                    actions[i] = ["CARE"] if pos == tgt else move_or_act(pos, tgt, tiles, reserved)
                    continue
            if roster_collect:
                tgt = claim_from(roster_collect)
                if tgt is not None:
                    actions[i] = ["COLLECT_FERTILIZER"] if pos == tgt else move_or_act(pos, tgt, tiles, reserved)
                    continue
            if roster_harvest_anim:
                tgt = claim_from(roster_harvest_anim)
                if tgt is not None:
                    actions[i] = ["HARVEST"] if pos == tgt else move_or_act(pos, tgt, tiles, reserved)
                    continue

            # Go to shed for pickup if backlog or need wheat for feed
            if plan_cows_shed > 0 or plan_sheep_shed > 0 or (roster_feed and inv.get("WHEAT", 0) == 0 and plan_wheat_shed > 0):
                tgt = nearest(pos, list(shed_pos), reserved)
                actions[i] = move_or_act(pos, tgt, tiles, reserved)
                continue

        # ===== Farm workers: plant / water / harvest plants =====
        plant_first = (
            ((day == 0 and n_plants < 18) or (day <= 2 and (melons < 8 or wheat_n < 8)))
            and backlog == 0
            and not holding_animal
        )

        if tile is None and hour <= 21 and (not is_live or plant_first):
            for c in plant_order:
                if seed_budget.get(c, 0) > 0:
                    seed_budget[c] -= 1
                    actions[i] = ["PLANT", c]
                    break
            if actions[i] is not None:
                continue

        # Navigation for farm
        tgt = nearest(pos, dying, reserved)
        if tgt is None:
            tgt = nearest(pos, need_water, reserved)
        if tgt is None:
            plant_harvest = [p for p in harvest if not (
                isinstance(tiles[p[1]][p[0]], dict) and tiles[p[1]][p[0]].get("animal")
            )]
            tgt = nearest(pos, plant_harvest, reserved)
        if tgt is None and inv.get("FERTILIZER", 0) > 0:
            tgt = nearest(pos, fert_need, reserved)
        if tgt is None:
            tgt = nearest(pos, weeds, reserved)
        if tgt is None and hour <= 21 and any(seed_budget.get(c, 0) > 0 for c in plant_order):
            tgt = nearest(pos, empty, reserved)
        if tgt is None and inv.get("WHEAT", 0) > 0 and roster_feed:
            tgt = claim_from(roster_feed)

        actions[i] = move_or_act(pos, tgt, tiles, reserved) if tgt is not None else ["PASS"]

    actions = [a if a is not None else ["PASS"] for a in actions]
    return {"farmer": actions[0], "hands": actions[1:], "market": market}