"""Quantitative comparison of high-score opponent replays."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

CHECK_DAYS = [5, 8, 10, 12, 15, 20, 25, 28]
FILES = [
    r"c:\Users\lvdiy\Downloads\89524757.json",
    r"c:\Users\lvdiy\Downloads\89536823.json",
    r"c:\Users\lvdiy\Downloads\89537381.json",
    r"c:\Users\lvdiy\Downloads\89537943.json",
    r"c:\Users\lvdiy\Downloads\89538510.json",
]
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


def board_counts(tiles):
    plants = Counter()
    anims = Counter()
    weeds = 0
    empty = 0
    for row in tiles:
        for tile in row:
            if tile is None:
                empty += 1
            elif isinstance(tile, dict):
                if tile.get("kind") == "PLANT":
                    plants[tile.get("crop")] += 1
                elif tile.get("kind") == "WEED":
                    weeds += 1
                elif tile.get("animal"):
                    anims[tile.get("animal")] += 1
    return plants, anims, weeds, empty


def analyze(path: str) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    steps = data["steps"]
    info = data.get("info", {})
    agents = [a.get("Name") for a in info.get("Agents", [])]
    rewards = data.get("rewards")
    out = {
        "ep": info.get("EpisodeId"),
        "teams": info.get("TeamNames", []),
        "agents": agents,
        "rewards": rewards,
        "seed": info.get("seed"),
        "players": [{}, {}],
    }

    sell_qty = [{}, {}]
    sell_rev_est = [{}, {}]
    buy_prod = [{}, {}]
    buy_seed = [{}, {}]
    buy_animal_by_day = [defaultdict(Counter), defaultdict(Counter)]
    hire_day = [defaultdict(int), defaultdict(int)]
    land_events = [[], []]
    wheat_buy_vol = [0, 0]
    berry_seed_vol = [0, 0]
    melon_seed_vol = [0, 0]
    wheat_sell_vol = [0, 0]
    market_ops = [Counter(), Counter()]
    checkpoints = {d: [None, None] for d in CHECK_DAYS}
    end_snap = [None, None]
    first_land2 = [None, None]
    first_land3 = [None, None]
    first_cow8 = [None, None]
    first_sheep6 = [None, None]
    first_berry20 = [None, None]
    first_berry35 = [None, None]
    max_cash = [0.0, 0.0]
    day0_open = [{}, {}]
    # late-game cash delta d20->end and revenue increments
    snap_d20_rev = [{}, {}]
    snap_d15_rev = [{}, {}]

    for t, st in enumerate(steps):
        obs0 = st[0].get("observation") or {}
        day = int(obs0.get("day", t // 24))
        hour = int(obs0.get("hour", t % 24))
        farms = obs0.get("farms") or []
        prices = (obs0.get("market") or {}).get("prices") or {}

        for pid in (0, 1):
            entry = st[pid] if isinstance(st[pid], dict) else {}
            act = entry.get("action") if isinstance(entry.get("action"), dict) else {}
            pobs = entry.get("observation") or {}
            priv = pobs.get("private") or {}
            shed = priv.get("shed") or {}
            seeds = priv.get("seeds") or {}

            for m in act.get("market") or []:
                if not isinstance(m, list) or not m:
                    continue
                op = m[0]
                market_ops[pid][op] += 1
                if op == "HIRE":
                    hire_day[pid][day] += 1
                elif op == "BUY_LAND":
                    land_events[pid].append((day, hour))
                elif op == "BUY_ANIMAL" and len(m) >= 3:
                    buy_animal_by_day[pid][day][m[1]] += int(m[2])
                elif op == "BUY_SEED" and len(m) >= 3:
                    buy_seed[pid][m[1]] = buy_seed[pid].get(m[1], 0) + int(m[2])
                    if m[1] == "STRAWBERRY":
                        berry_seed_vol[pid] += int(m[2])
                    if m[1] == "MELON":
                        melon_seed_vol[pid] += int(m[2])
                elif op == "BUY_PRODUCT" and len(m) >= 3:
                    buy_prod[pid][m[1]] = buy_prod[pid].get(m[1], 0) + int(m[2])
                    if m[1] == "WHEAT":
                        wheat_buy_vol[pid] += int(m[2])
                elif op == "SELL" and len(m) >= 3:
                    sku, n = m[1], int(m[2])
                    sell_qty[pid][sku] = sell_qty[pid].get(sku, 0) + n
                    px = float(prices.get(sku, BASE.get(sku, 0)))
                    sell_rev_est[pid][sku] = sell_rev_est[pid].get(sku, 0) + px * n
                    if sku == "WHEAT":
                        wheat_sell_vol[pid] += n

            if farms and pid < len(farms):
                f = farms[pid]
                money = float(f.get("money", 0))
                max_cash[pid] = max(max_cash[pid], money)
                plants, anims, weeds, empty = board_counts(f["tiles"])
                hands = len(f.get("hands") or [])
                unlocked = len(f.get("unlocked_quadrants") or [])
                cows = anims.get("COW", 0)
                sheep = anims.get("SHEEP", 0)
                berry = plants.get("STRAWBERRY", 0)
                if first_land2[pid] is None and unlocked >= 2:
                    first_land2[pid] = day
                if first_land3[pid] is None and unlocked >= 3:
                    first_land3[pid] = day
                if first_cow8[pid] is None and cows >= 8:
                    first_cow8[pid] = day
                if first_sheep6[pid] is None and sheep >= 6:
                    first_sheep6[pid] = day
                if first_berry20[pid] is None and berry >= 20:
                    first_berry20[pid] = day
                if first_berry35[pid] is None and berry >= 35:
                    first_berry35[pid] = day

                if day == 0 and hour == 6:
                    day0_open[pid] = {
                        "money": money,
                        "hands": hands,
                        "plants": dict(plants),
                        "animals": dict(anims),
                        "shed": dict(shed),
                        "seeds": dict(seeds),
                    }

                if hour == 0 and day in CHECK_DAYS:
                    checkpoints[day][pid] = {
                        "cash": money,
                        "cows": cows,
                        "sheep": sheep,
                        "chickens": anims.get("CHICKEN", 0),
                        "hands": hands,
                        "land": unlocked,
                        "berry": berry,
                        "melon": plants.get("MELON", 0),
                        "wheat_board": plants.get("WHEAT", 0),
                        "tomato": plants.get("TOMATO", 0),
                        "wheat_shed": int(shed.get("WHEAT", 0)),
                        "milk_shed": int(shed.get("MILK", 0)),
                        "wool_shed": int(shed.get("WOOL", 0)),
                        "berry_shed": int(shed.get("STRAWBERRY", 0)),
                        "melon_shed": int(shed.get("MELON", 0)),
                        "sell_milk_cum": sell_qty[pid].get("MILK", 0),
                        "sell_wool_cum": sell_qty[pid].get("WOOL", 0),
                        "sell_berry_cum": sell_qty[pid].get("STRAWBERRY", 0),
                        "sell_melon_cum": sell_qty[pid].get("MELON", 0),
                        "sell_wheat_cum": sell_qty[pid].get("WHEAT", 0),
                        "rev_milk": sell_rev_est[pid].get("MILK", 0),
                        "rev_wool": sell_rev_est[pid].get("WOOL", 0),
                        "rev_berry": sell_rev_est[pid].get("STRAWBERRY", 0),
                        "rev_melon": sell_rev_est[pid].get("MELON", 0),
                        "rev_wheat": sell_rev_est[pid].get("WHEAT", 0),
                        "wheat_buy_cum": buy_prod[pid].get("WHEAT", 0),
                        "berry_seed_cum": buy_seed[pid].get("STRAWBERRY", 0),
                    }
                    if day == 15:
                        snap_d15_rev[pid] = dict(sell_rev_est[pid])
                    if day == 20:
                        snap_d20_rev[pid] = dict(sell_rev_est[pid])

                if t == len(steps) - 1:
                    end_snap[pid] = {
                        "cash": money,
                        "hands": hands,
                        "land": unlocked,
                        "plants": dict(plants),
                        "animals": dict(anims),
                        "shed_wheat": int(shed.get("WHEAT", 0)),
                        "sell_qty": dict(sell_qty[pid]),
                        "sell_rev_est": {k: round(v, 1) for k, v in sell_rev_est[pid].items()},
                        "late_rev_d20_end": {
                            k: round(sell_rev_est[pid].get(k, 0) - snap_d20_rev[pid].get(k, 0), 1)
                            for k in set(sell_rev_est[pid]) | set(snap_d20_rev[pid])
                        },
                        "late_rev_d15_end": {
                            k: round(sell_rev_est[pid].get(k, 0) - snap_d15_rev[pid].get(k, 0), 1)
                            for k in set(sell_rev_est[pid]) | set(snap_d15_rev[pid])
                        },
                    }

    for pid in (0, 1):
        cow_days = []
        sheep_days = []
        for d, c in sorted(buy_animal_by_day[pid].items()):
            if c.get("COW"):
                cow_days.append((d, c["COW"]))
            if c.get("SHEEP"):
                sheep_days.append((d, c["SHEEP"]))
        out["players"][pid] = {
            "name": agents[pid] if pid < len(agents) else "?",
            "reward": rewards[pid] if rewards else None,
            "max_cash": max_cash[pid],
            "end": end_snap[pid],
            "checkpoints": {str(d): checkpoints[d][pid] for d in CHECK_DAYS},
            "hire_by_day": {str(d): hire_day[pid][d] for d in range(30) if hire_day[pid][d]},
            "hire_total": sum(hire_day[pid].values()),
            "land_events": land_events[pid],
            "first_land2": first_land2[pid],
            "first_land3": first_land3[pid],
            "first_cow8": first_cow8[pid],
            "first_sheep6": first_sheep6[pid],
            "first_berry20": first_berry20[pid],
            "first_berry35": first_berry35[pid],
            "cow_buys": cow_days,
            "sheep_buys": sheep_days,
            "wheat_buy_vol": wheat_buy_vol[pid],
            "wheat_sell_vol": wheat_sell_vol[pid],
            "berry_seed_vol": berry_seed_vol[pid],
            "melon_seed_vol": melon_seed_vol[pid],
            "buy_seed": buy_seed[pid],
            "buy_prod": buy_prod[pid],
            "market_ops": dict(market_ops[pid]),
            "day0_h6": day0_open[pid],
            "total_rev_est": round(sum(sell_rev_est[pid].values()), 1),
            "rev_breakdown": {
                k: round(v, 1)
                for k, v in sorted(sell_rev_est[pid].items(), key=lambda x: -x[1])
            },
        }
    return out


def main():
    results = []
    for f in FILES:
        print("analyzing", Path(f).name, "...")
        results.append(analyze(f))

    for r in results:
        print("\n" + "=" * 80)
        print(f"EP {r['ep']} seed={r['seed']} rewards={r['rewards']} agents={r['agents']}")
        for pid, p in enumerate(r["players"]):
            print(
                f"\n--- P{pid} {p['name']} end={p['reward']} "
                f"maxcash={p['max_cash']:.0f} total_rev_est={p['total_rev_est']} ---"
            )
            print("rev", p["rev_breakdown"])
            print(
                "land_events",
                p["land_events"],
                "first L2/L3",
                p["first_land2"],
                p["first_land3"],
            )
            print(
                "first cow8/sheep6/berry20/35",
                p["first_cow8"],
                p["first_sheep6"],
                p["first_berry20"],
                p["first_berry35"],
            )
            print("hire_total", p["hire_total"], "hire_by_day", p["hire_by_day"])
            print("cow_buys", p["cow_buys"])
            print("sheep_buys", p["sheep_buys"])
            print(
                "wheat buy/sell",
                p["wheat_buy_vol"],
                p["wheat_sell_vol"],
                "berry_seed",
                p["berry_seed_vol"],
                "melon_seed",
                p["melon_seed_vol"],
            )
            print("buy_seed", p["buy_seed"])
            print("buy_prod", p["buy_prod"])
            print("day0_h6", p["day0_h6"])
            print("late_rev d20->end", p["end"].get("late_rev_d20_end"))
            print("late_rev d15->end", p["end"].get("late_rev_d15_end"))
            print("checkpoints:")
            for d in CHECK_DAYS:
                c = p["checkpoints"][str(d)]
                if not c:
                    print(f"  d{d}: None")
                    continue
                print(
                    f"  d{d}: cash={c['cash']:.0f} C={c['cows']} S={c['sheep']} "
                    f"H={c['hands']} L={c['land']} berry={c['berry']} melon={c['melon']} "
                    f"wBoard={c['wheat_board']} wShed={c['wheat_shed']} | "
                    f"soldMWBMelWh={c['sell_milk_cum']}/{c['sell_wool_cum']}/"
                    f"{c['sell_berry_cum']}/{c['sell_melon_cum']}/{c['sell_wheat_cum']} "
                    f"revMWB={c['rev_milk']:.0f}/{c['rev_wool']:.0f}/{c['rev_berry']:.0f}"
                )
            e = p["end"]
            print("END plants", e["plants"], "animals", e["animals"], "sell_qty", e["sell_qty"])

    print("\n" + "#" * 80)
    print("AGGREGATE high scorers (>=95000)")
    hi = []
    for r in results:
        for p in r["players"]:
            if p["reward"] and p["reward"] >= 95000:
                hi.append((r["ep"], p))
    print("n=", len(hi))
    for d in CHECK_DAYS:
        rows = [p["checkpoints"][str(d)] for ep, p in hi if p["checkpoints"][str(d)]]
        if not rows:
            continue

        def avg(k, rows=rows):
            return sum(r[k] for r in rows) / len(rows)

        print(
            f"AVG d{d}: cash={avg('cash'):.0f} C={avg('cows'):.1f} S={avg('sheep'):.1f} "
            f"H={avg('hands'):.1f} L={avg('land'):.1f} berry={avg('berry'):.1f} "
            f"melon={avg('melon'):.1f} wShed={avg('wheat_shed'):.1f} "
            f"soldB={avg('sell_berry_cum'):.0f} soldM={avg('sell_milk_cum'):.0f} "
            f"soldW={avg('sell_wool_cum'):.0f} soldWh={avg('sell_wheat_cum'):.0f} "
            f"revB={avg('rev_berry'):.0f} revM={avg('rev_milk'):.0f} "
            f"revW={avg('rev_wool'):.0f} revWh={avg('rev_wheat'):.0f} "
            f"revMel={avg('rev_melon'):.0f}"
        )

    rev_sum = defaultdict(float)
    late_sum = defaultdict(float)
    for ep, p in hi:
        for k, v in p["rev_breakdown"].items():
            rev_sum[k] += v
        for k, v in (p["end"].get("late_rev_d20_end") or {}).items():
            late_sum[k] += v
    n = len(hi)
    print("AVG end reward", sum(p["reward"] for ep, p in hi) / n)
    print(
        "AVG rev breakdown",
        {k: round(v / n, 1) for k, v in sorted(rev_sum.items(), key=lambda x: -x[1])},
    )
    print(
        "AVG late d20->end rev",
        {k: round(v / n, 1) for k, v in sorted(late_sum.items(), key=lambda x: -x[1])},
    )
    print(
        "AVG wheat buy/sell",
        sum(p["wheat_buy_vol"] for ep, p in hi) / n,
        sum(p["wheat_sell_vol"] for ep, p in hi) / n,
    )
    print(
        "AVG berry/melon seeds",
        sum(p["berry_seed_vol"] for ep, p in hi) / n,
        sum(p["melon_seed_vol"] for ep, p in hi) / n,
    )
    print(
        "AVG first L2/L3",
        sum(p["first_land2"] or 0 for ep, p in hi) / n,
        sum(p["first_land3"] or 0 for ep, p in hi) / n,
    )
    print(
        "AVG first cow8/sheep6/b20/b35",
        sum((p["first_cow8"] or 99) for ep, p in hi) / n,
        sum((p["first_sheep6"] or 99) for ep, p in hi) / n,
        sum((p["first_berry20"] or 99) for ep, p in hi) / n,
        sum((p["first_berry35"] or 99) for ep, p in hi) / n,
    )
    print("AVG hire_total", sum(p["hire_total"] for ep, p in hi) / n)

    # senkin13 only
    sk = [(ep, p) for ep, p in hi if "senkin" in (p["name"] or "").lower()]
    print("\nSENKIN13 only n=", len(sk))
    if sk:
        ns = len(sk)
        print("AVG reward", sum(p["reward"] for ep, p in sk) / ns)
        for d in CHECK_DAYS:
            rows = [p["checkpoints"][str(d)] for ep, p in sk if p["checkpoints"][str(d)]]

            def avg(k, rows=rows):
                return sum(r[k] for r in rows) / len(rows)

            print(
                f"SK d{d}: cash={avg('cash'):.0f} C={avg('cows'):.1f} S={avg('sheep'):.1f} "
                f"H={avg('hands'):.1f} L={avg('land'):.1f} berry={avg('berry'):.1f} "
                f"melon={avg('melon'):.1f} soldB/M/W/Wh="
                f"{avg('sell_berry_cum'):.0f}/{avg('sell_milk_cum'):.0f}/"
                f"{avg('sell_wool_cum'):.0f}/{avg('sell_wheat_cum'):.0f}"
            )

    outp = Path(r"c:\kg\data\replay_gap_analysis.json")
    outp.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote", outp)


if __name__ == "__main__":
    main()
