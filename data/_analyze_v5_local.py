"""Run agent_v5 vs starter seeds 0-4 and extract same checkpoints as opponent analysis."""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"c:\kg")
sys.path.insert(0, str(ROOT))

CHECK_DAYS = [5, 8, 10, 12, 15, 20, 25, 28]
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


def load_v5():
    path = ROOT / "agent_v5.py"
    spec = importlib.util.spec_from_file_location("agent_v5_local", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def board_counts(tiles):
    plants = Counter()
    anims = Counter()
    for row in tiles:
        for tile in row:
            if isinstance(tile, dict):
                if tile.get("kind") == "PLANT":
                    plants[tile.get("crop")] += 1
                elif tile.get("animal"):
                    anims[tile.get("animal")] += 1
    return plants, anims


def extract_from_env(env, pid=0):
    steps = env.steps
    sell_qty = {}
    sell_rev = {}
    buy_prod = {}
    buy_seed = {}
    buy_animal_by_day = defaultdict(Counter)
    hire_day = defaultdict(int)
    land_events = []
    wheat_buy = wheat_sell = berry_seed = melon_seed = 0
    checkpoints = {}
    first = {
        "land2": None,
        "land3": None,
        "cow8": None,
        "sheep6": None,
        "berry20": None,
        "berry35": None,
    }
    day0_h6 = {}
    snap_d20 = {}
    end = {}

    for t, st in enumerate(steps):
        obs0 = st[0].observation if hasattr(st[0], "observation") else st[0].get("observation")
        # kaggle env may use AttrDict
        if not isinstance(obs0, dict):
            obs0 = dict(obs0)
        day = int(obs0.get("day", t // 24))
        hour = int(obs0.get("hour", t % 24))
        farms = obs0.get("farms") or []
        prices = (obs0.get("market") or {}).get("prices") or {}

        entry = st[pid]
        act = entry.action if hasattr(entry, "action") else entry.get("action")
        if act is None:
            act = {}
        elif not isinstance(act, dict):
            act = dict(act)

        pobs = entry.observation if hasattr(entry, "observation") else entry.get("observation")
        if pobs is not None and not isinstance(pobs, dict):
            pobs = dict(pobs)
        priv = (pobs or {}).get("private") or {}
        if priv and not isinstance(priv, dict):
            priv = dict(priv)
        shed = priv.get("shed") or {}
        seeds = priv.get("seeds") or {}

        for m in act.get("market") or []:
            if not isinstance(m, (list, tuple)) or not m:
                continue
            op = m[0]
            if op == "HIRE":
                hire_day[day] += 1
            elif op == "BUY_LAND":
                land_events.append((day, hour))
            elif op == "BUY_ANIMAL" and len(m) >= 3:
                buy_animal_by_day[day][m[1]] += int(m[2])
            elif op == "BUY_SEED" and len(m) >= 3:
                buy_seed[m[1]] = buy_seed.get(m[1], 0) + int(m[2])
                if m[1] == "STRAWBERRY":
                    berry_seed += int(m[2])
                if m[1] == "MELON":
                    melon_seed += int(m[2])
            elif op == "BUY_PRODUCT" and len(m) >= 3:
                buy_prod[m[1]] = buy_prod.get(m[1], 0) + int(m[2])
                if m[1] == "WHEAT":
                    wheat_buy += int(m[2])
            elif op == "SELL" and len(m) >= 3:
                sku, n = m[1], int(m[2])
                sell_qty[sku] = sell_qty.get(sku, 0) + n
                px = float(prices.get(sku, BASE.get(sku, 0)))
                sell_rev[sku] = sell_rev.get(sku, 0) + px * n
                if sku == "WHEAT":
                    wheat_sell += n

        if farms and pid < len(farms):
            f = farms[pid]
            if not isinstance(f, dict):
                f = dict(f)
            money = float(f.get("money", 0))
            plants, anims = board_counts(f["tiles"])
            # hands at hour>=1 more meaningful
            hands = len(f.get("hands") or [])
            unlocked = len(f.get("unlocked_quadrants") or [])
            cows = anims.get("COW", 0)
            sheep = anims.get("SHEEP", 0)
            berry = plants.get("STRAWBERRY", 0)
            if first["land2"] is None and unlocked >= 2:
                first["land2"] = day
            if first["land3"] is None and unlocked >= 3:
                first["land3"] = day
            if first["cow8"] is None and cows >= 8:
                first["cow8"] = day
            if first["sheep6"] is None and sheep >= 6:
                first["sheep6"] = day
            if first["berry20"] is None and berry >= 20:
                first["berry20"] = day
            if first["berry35"] is None and berry >= 35:
                first["berry35"] = day
            if day == 0 and hour == 6:
                day0_h6 = {
                    "money": money,
                    "hands": hands,
                    "plants": dict(plants),
                    "animals": dict(anims),
                    "shed_wheat": int(shed.get("WHEAT", 0)),
                    "seeds": dict(seeds) if isinstance(seeds, dict) else {},
                }
            # snapshot hour 1 for hands visibility; also keep hour 0 cash
            if day in CHECK_DAYS and hour == 1:
                checkpoints[day] = {
                    "cash": money,
                    "cows": cows,
                    "sheep": sheep,
                    "hands": hands,
                    "land": unlocked,
                    "berry": berry,
                    "melon": plants.get("MELON", 0),
                    "wheat_board": plants.get("WHEAT", 0),
                    "wheat_shed": int(shed.get("WHEAT", 0)),
                    "sell_milk_cum": sell_qty.get("MILK", 0),
                    "sell_wool_cum": sell_qty.get("WOOL", 0),
                    "sell_berry_cum": sell_qty.get("STRAWBERRY", 0),
                    "sell_melon_cum": sell_qty.get("MELON", 0),
                    "sell_wheat_cum": sell_qty.get("WHEAT", 0),
                    "rev_milk": sell_rev.get("MILK", 0),
                    "rev_wool": sell_rev.get("WOOL", 0),
                    "rev_berry": sell_rev.get("STRAWBERRY", 0),
                    "rev_melon": sell_rev.get("MELON", 0),
                    "rev_wheat": sell_rev.get("WHEAT", 0),
                }
                if day == 20:
                    snap_d20 = dict(sell_rev)
            if t == len(steps) - 1:
                end = {
                    "cash": money,
                    "hands": hands,
                    "land": unlocked,
                    "plants": dict(plants),
                    "animals": dict(anims),
                    "sell_qty": dict(sell_qty),
                    "rev_breakdown": {
                        k: round(v, 1) for k, v in sorted(sell_rev.items(), key=lambda x: -x[1])
                    },
                    "late_rev_d20_end": {
                        k: round(sell_rev.get(k, 0) - snap_d20.get(k, 0), 1)
                        for k in set(sell_rev) | set(snap_d20)
                    },
                }

    cow_buys = [(d, c["COW"]) for d, c in sorted(buy_animal_by_day.items()) if c.get("COW")]
    sheep_buys = [(d, c["SHEEP"]) for d, c in sorted(buy_animal_by_day.items()) if c.get("SHEEP")]
    return {
        "reward": end.get("cash"),
        "end": end,
        "checkpoints": {str(d): checkpoints.get(d) for d in CHECK_DAYS},
        "hire_by_day": {str(d): hire_day[d] for d in range(30) if hire_day[d]},
        "hire_total": sum(hire_day.values()),
        "land_events": land_events,
        "first": first,
        "cow_buys": cow_buys,
        "sheep_buys": sheep_buys,
        "wheat_buy": wheat_buy,
        "wheat_sell": wheat_sell,
        "berry_seed": berry_seed,
        "melon_seed": melon_seed,
        "buy_seed": buy_seed,
        "buy_prod": buy_prod,
        "day0_h6": day0_h6,
        "total_rev_est": round(sum(sell_rev.values()), 1),
        "rev_breakdown": {
            k: round(v, 1) for k, v in sorted(sell_rev.items(), key=lambda x: -x[1])
        },
    }


def main():
    from kaggle_environments import make

    mod = load_v5()
    print("CFG", json.dumps(mod.CFG, indent=2))
    seeds = [0, 1, 2, 3, 4]
    results = []
    for seed in seeds:
        print(f"running seed {seed}...")
        env = make("kaggriculture", debug=False, configuration={"seed": seed})
        env.run([mod.agent, "starter"])
        r = extract_from_env(env, pid=0)
        r["seed"] = seed
        opp = float(env.steps[-1][1].observation["farms"][1]["money"])
        r["opp_cash"] = opp
        results.append(r)
        print(
            f"  v5={r['reward']:.0f} starter={opp:.0f} "
            f"berry_seed={r['berry_seed']} wheat_buy/sell={r['wheat_buy']}/{r['wheat_sell']} "
            f"first={r['first']}"
        )

    moneys = [r["reward"] for r in results]
    print("\nV5 vs starter seeds 0-4:", moneys)
    print("mean", statistics.mean(moneys), "median", statistics.median(moneys))

    print("\nAVG checkpoints:")
    for d in CHECK_DAYS:
        rows = [r["checkpoints"][str(d)] for r in results if r["checkpoints"].get(str(d))]
        if not rows:
            continue

        def avg(k, rows=rows):
            return sum(x[k] for x in rows) / len(rows)

        print(
            f"  d{d}: cash={avg('cash'):.0f} C={avg('cows'):.1f} S={avg('sheep'):.1f} "
            f"H={avg('hands'):.1f} L={avg('land'):.1f} berry={avg('berry'):.1f} "
            f"melon={avg('melon'):.1f} wShed={avg('wheat_shed'):.1f} "
            f"soldB/M/W/Wh={avg('sell_berry_cum'):.0f}/{avg('sell_milk_cum'):.0f}/"
            f"{avg('sell_wool_cum'):.0f}/{avg('sell_wheat_cum'):.0f} "
            f"revB/M/W/Wh={avg('rev_berry'):.0f}/{avg('rev_milk'):.0f}/"
            f"{avg('rev_wool'):.0f}/{avg('rev_wheat'):.0f}"
        )

    rev_sum = defaultdict(float)
    late_sum = defaultdict(float)
    for r in results:
        for k, v in r["rev_breakdown"].items():
            rev_sum[k] += v
        for k, v in (r["end"].get("late_rev_d20_end") or {}).items():
            late_sum[k] += v
    n = len(results)
    print("AVG rev", {k: round(v / n, 1) for k, v in sorted(rev_sum.items(), key=lambda x: -x[1])})
    print(
        "AVG late d20->end",
        {k: round(v / n, 1) for k, v in sorted(late_sum.items(), key=lambda x: -x[1])},
    )
    print(
        "AVG wheat buy/sell",
        sum(r["wheat_buy"] for r in results) / n,
        sum(r["wheat_sell"] for r in results) / n,
    )
    print(
        "AVG berry/melon seeds",
        sum(r["berry_seed"] for r in results) / n,
        sum(r["melon_seed"] for r in results) / n,
    )
    print(
        "AVG first L2/L3/cow8/sheep6/b20/b35",
        sum((r["first"]["land2"] or 99) for r in results) / n,
        sum((r["first"]["land3"] or 99) for r in results) / n,
        sum((r["first"]["cow8"] or 99) for r in results) / n,
        sum((r["first"]["sheep6"] or 99) for r in results) / n,
        sum((r["first"]["berry20"] or 99) for r in results) / n,
        sum((r["first"]["berry35"] or 99) for r in results) / n,
    )
    print("AVG hire_total", sum(r["hire_total"] for r in results) / n)
    for r in results:
        print(
            f"seed{r['seed']}: land={r['land_events']} cow_buys={r['cow_buys']} "
            f"sheep={r['sheep_buys']} hire_early={ {k:r['hire_by_day'].get(k) for k in map(str,range(12))} }"
        )
        print(f"  day0_h6={r['day0_h6']}")
        print(f"  end plants/animals={r['end'].get('plants')}/{r['end'].get('animals')}")
        print(f"  rev={r['rev_breakdown']}")

    outp = ROOT / "data" / "v5_local_gap.json"
    outp.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote", outp)


if __name__ == "__main__":
    main()
