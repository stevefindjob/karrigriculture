"""Micro executor: BFS pathing + on-tile farm/livestock ops (from agent_v4)."""
from __future__ import annotations

from collections import deque

SEED_COST = {"WHEAT": 10, "CARROT": 20, "TOMATO": 50, "STRAWBERRY": 100, "MELON": 80}
FIRST_YIELD = {"WHEAT": 2, "CARROT": 2, "TOMATO": 8, "STRAWBERRY": 10, "MELON": 10}
MAX_YIELD_DAY = {"WHEAT": 4, "CARROT": 3, "MELON": 12}
ONGOING = {"TOMATO", "STRAWBERRY"}
DIRS = [("NORTH", 0, -1), ("SOUTH", 0, 1), ("WEST", -1, 0), ("EAST", 1, 0)]
FIB = [1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89]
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
                        dying.append(pos)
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
                    dying.append(pos)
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


def plant_order_for_macro(macro: str | None, day: int):
    if macro == "EXPAND_BERRY":
        return ("STRAWBERRY", "MELON", "WHEAT")
    if macro == "EXPAND_MELON":
        return ("MELON", "WHEAT", "STRAWBERRY")
    if macro == "EXPAND_WHEAT":
        return ("WHEAT", "MELON", "STRAWBERRY")
    # Top open: wheat-heavy then melon; berry after land
    if day <= 4:
        return ("MELON", "WHEAT", "STRAWBERRY")
    if day <= 20:
        return ("STRAWBERRY", "MELON", "WHEAT")
    return ("STRAWBERRY", "WHEAT", "MELON")


def execute_units(obs, plant_order=None):
    """Return farmer/hands action lists (no market)."""
    player = obs["player"]
    me = obs["farms"][player]
    private = obs["private"]
    day = int(obs.get("day", 0))
    hour = int(obs.get("hour", 0))
    tiles = me["tiles"]
    shed_pos = set(shed_tiles(len(tiles)))
    seeds = dict(private.get("seeds", {}))
    shed = dict(private.get("shed", {}))

    (
        empty, dying, need_water, harvest, weeds, animals,
        empty_pasture, fert_tiles, fert_need, unfed, uncared, counts, animal_counts,
    ) = scan(tiles, day)

    n_animals = len(animals)
    cows_board = animal_counts.get("COW", 0)
    cows_shed = int(shed.get("COW", 0))
    sheep_shed = int(shed.get("SHEEP", 0))
    melons = counts.get("MELON", 0)
    wheat_n = counts.get("WHEAT", 0)
    n_plants = sum(counts.values())
    backlog = cows_shed + sheep_shed

    if plant_order is None:
        plant_order = plant_order_for_macro(None, day)

    positions = [tuple(me["farmer"])] + [tuple(p) for p in me.get("hands", [])]
    inventories = list(private.get("inventories", [{}]))
    while len(inventories) < len(positions):
        inventories.append({})

    reserved = set()
    seed_budget = {c: int(seeds.get(c, 0)) for c in SEED_COST}
    plan_cows_shed = cows_shed
    plan_sheep_shed = sheep_shed
    plan_wheat_shed = int(shed.get("WHEAT", 0))

    n_units = len(positions)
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

        if is_live or holding_animal:
            if tile is None and holding_animal and hour <= 21:
                actions[i] = ["BUILD_PASTURE"]
                continue
            if holding_animal:
                tgt = nearest(pos, empty_pasture, reserved) or nearest(pos, empty, reserved)
                actions[i] = move_or_act(pos, tgt, tiles, reserved)
                continue
            if pos in shed_pos:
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
                if goods >= 3:
                    actions[i] = ["DROP"]
                    continue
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
            if plan_cows_shed > 0 or plan_sheep_shed > 0 or (roster_feed and inv.get("WHEAT", 0) == 0 and plan_wheat_shed > 0):
                tgt = nearest(pos, list(shed_pos), reserved)
                actions[i] = move_or_act(pos, tgt, tiles, reserved)
                continue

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
    return actions[0], actions[1:]


def build_expansion_market(obs, macro: str | None = None, money_budget: float | None = None):
    """Hire / land / seed / animal buys — cadence distilled from top replays.

    Top median-ish targets (from leaderboard episodes):
      d2: melon~7 wheat~11 cow~3 sheep~1
      d8: melon~9 berry~4 cow~6 sheep~2
      d10: berry~11 cow~8 sheep~5, land x2
      d12: berry~21, land x3
      d15: berry~37 cow~8 sheep~6
    """
    player = obs["player"]
    me = obs["farms"][player]
    private = obs["private"]
    day = int(obs.get("day", 0))
    hour = int(obs.get("hour", 0))
    money = float(me["money"]) if money_budget is None else float(money_budget)
    tiles = me["tiles"]
    seeds = dict(private.get("seeds", {}))
    shed = dict(private.get("shed", {}))
    unlocked = len(me.get("unlocked_quadrants", ["NW"]))
    hires_today = int(me.get("hires_today", 0))

    (
        empty, _d, _nw, _h, _w, animals,
        empty_pasture, _ft, _fn, _uf, _uc, counts, animal_counts,
    ) = scan(tiles, day)

    cows_board = animal_counts.get("COW", 0)
    sheep_board = animal_counts.get("SHEEP", 0)
    cows_shed = int(shed.get("COW", 0))
    sheep_shed = int(shed.get("SHEEP", 0))
    melons = counts.get("MELON", 0)
    berries = counts.get("STRAWBERRY", 0)
    backlog = cows_shed + sheep_shed
    market = []

    # Staffing: don't outspend day0 capital before livestock is on board
    if day == 0:
        target_hands = 5
    elif day < 8:
        target_hands = 7
    elif day < 12:
        target_hands = 11
    else:
        target_hands = 13
    if macro == "HIRE_PUSH":
        target_hands = min(15, target_hands + 2)
    while hires_today < target_hands and len(market) < 7:
        cost = FIB[min(hires_today, len(FIB) - 1)]
        if money < cost + 20:
            break
        market.append(["HIRE"])
        money -= cost
        hires_today += 1

    if day == 0 and hour <= 2:
        # Stable open: melon+wheat+4 cows first; sheep after cash recovers
        if seeds.get("MELON", 0) < 8 and money >= 80 and len(market) < 10:
            n = min(8 - seeds.get("MELON", 0), int(money // 80))
            if n > 0:
                market.append(["BUY_SEED", "MELON", n])
                money -= 80 * n
                seeds["MELON"] = seeds.get("MELON", 0) + n
        if seeds.get("WHEAT", 0) < 14 and money >= 10 and len(market) < 10:
            n = min(14 - seeds.get("WHEAT", 0), int(money // 10))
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

    if 3 <= day <= 22:
        # Berry wall: slow early, surge after first/second land
        if day < 8:
            want_b = 4
        elif day < 10:
            want_b = 12
        elif day < 12:
            want_b = 22
        elif day < 15:
            want_b = 38
        else:
            want_b = 42
        if macro == "EXPAND_BERRY":
            want_b = min(50, want_b + 4)
        have_b = berries + seeds.get("STRAWBERRY", 0)
        if have_b < want_b and money >= 100 and len(empty) > 0 and len(market) < 10:
            n = min(want_b - have_b, 10, int(money // 100))
            if n > 0:
                market.append(["BUY_SEED", "STRAWBERRY", n])
                money -= 100 * n
                seeds["STRAWBERRY"] = seeds.get("STRAWBERRY", 0) + n

        if backlog == 0:
            # Livestock: cows to ~6 by d8, ~8 by d10; sheep ramp with land
            if day < 5:
                want_cows, want_sheep = 4, 1
            elif day < 8:
                want_cows, want_sheep = 6, 2
            elif day < 10:
                want_cows, want_sheep = 8, 5
            else:
                want_cows, want_sheep = 8, 6
            if macro == "EXPAND_COW":
                want_cows += 1
            if macro == "EXPAND_SHEEP":
                want_sheep += 1
            if cows_board < want_cows and money >= 450 and len(empty) + len(empty_pasture) > 1 and len(market) < 10:
                market.append(["BUY_ANIMAL", "COW", 1])
                money -= 400
            if sheep_board < want_sheep and money >= 550 and len(empty) + len(empty_pasture) > 1 and len(market) < 10:
                market.append(["BUY_ANIMAL", "SHEEP", 1])
                money -= 500

        melon_cap = 10
        if macro == "EXPAND_MELON":
            melon_cap = 14
        if day <= 12 and melons + seeds.get("MELON", 0) < melon_cap and money >= 160 and len(market) < 10:
            n = min(2, int(money // 80))
            if n > 0:
                market.append(["BUY_SEED", "MELON", n])
                money -= 80 * n

    # Land earlier: tops often at 2 by d10 and 3 by d12
    land_bias = macro == "BUY_LAND"
    if unlocked == 1 and day >= 7 and money >= 1100 and len(market) < 10:
        if len(empty) <= 10 or money >= 1800 or berries + seeds.get("STRAWBERRY", 0) >= 3 or land_bias:
            market.append(["BUY_LAND"])
            money -= 1000
    if unlocked == 2 and day >= 9 and money >= 2100 and len(market) < 10:
        if len(empty) <= 12 or berries >= 8 or money >= 3000 or land_bias:
            market.append(["BUY_LAND"])
            money -= 2000
    if unlocked == 3 and day >= 11 and money >= 4200 and len(market) < 10:
        market.append(["BUY_LAND"])
        money -= 4000

    if seeds.get("WHEAT", 0) < 3 and money > 60 and day < 24 and len(market) < 10:
        n = min(4, max(1, int(money // 10) // 3))
        market.append(["BUY_SEED", "WHEAT", n])
        money -= 10 * n

    # Feed buffer from market product when livestock present
    n_animals = cows_board + sheep_board + animal_counts.get("GOOSE", 0)
    need_wheat = max(n_animals + 2, 8 if day == 0 else n_animals + 2)
    have_w = int(shed.get("WHEAT", 0))
    if have_w < need_wheat and (n_animals > 0 or cows_shed or sheep_shed or day == 0) and len(market) < 10:
        prices = obs.get("market", {}).get("prices", {})
        wp = float(prices.get("WHEAT", 25))
        buy_n = need_wheat - have_w
        if money > wp * buy_n + 40:
            market.append(["BUY_PRODUCT", "WHEAT", buy_n])
            money -= wp * buy_n

    return market[:10], money
