"""Small grid sweep over agent_v5 CFG knobs.

Examples:
  .\\.venv\\Scripts\\python.exe pipeline\\sweep_v5.py --mode berry-hire --seeds 0 1 2 3 4
  .\\.venv\\Scripts\\python.exe pipeline\\sweep_v5.py --quick --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import itertools
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_v5():
    path = ROOT / "agent_v5.py"
    spec = importlib.util.spec_from_file_location("agent_v5_sweep", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def eval_cfg(mod, cfg: dict, seeds: list[int], opponent: str = "starter") -> dict:
    from kaggle_environments import make

    # keep unspecified keys from current module defaults
    merged = dict(mod.CFG)
    merged.update(cfg)
    mod.CFG.clear()
    mod.CFG.update(merged)
    moneys = []
    for seed in seeds:
        env = make("kaggriculture", debug=False, configuration={"seed": seed})
        if opponent != "starter":
            raise ValueError(opponent)
        env.run([mod.agent, "starter"])
        moneys.append(float(env.steps[-1][0].observation["farms"][0]["money"]))
    return {
        "mean": statistics.mean(moneys),
        "median": statistics.median(moneys),
        "min": min(moneys),
        "max": max(moneys),
        "moneys": moneys,
    }


def param_grid(mode: str):
    if mode == "quick":
        return {
            "cow_mid": [5, 6, 7],
            "cow_late": [7, 8],
            "cow_late_day": [12],
            "land2_day": [8, 9, 10],
            "land2_money": [2100],
            "land3_day": [11, 12],
            "land3_money": [4500],
        }
    if mode == "berry-hire":
        # ~36 configs: berry wall + hire + land1 money
        return {
            "berry_d8": [4, 8],
            "berry_d10": [12, 20],
            "berry_d12": [22, 30, 38],
            "hire_early": [5, 6, 7],
            "hire_late": [12, 13, 14],
            "land1_money": [1000, 1100, 1300],
        }
    if mode == "land-stock":
        # compact ~24: land timing × max_land × livestock offset × hire/berry
        return {
            "land1_day": [7, 8],
            "land2_day": [9, 10],
            "max_land": [3, 4],
            "cow_offset": [-1, 0, 1],
            "hire_late": [11, 12],
            "berry_late": [38, 42],
        }
    if mode == "midcash":
        return {
            "cash_crisis": [150, 250, 400],
            "needy_fruit_thr": [0.28, 0.32, 0.36],
            "needy_drip_n": [3, 4, 5],
            "max_sell_orders": [4, 5, 6],
            "berry_buy_cap_tight": [4, 5, 6],
        }
    if mode == "late-curve":
        return {
            "berry_late": [36, 38, 42],
            "hire_late": [11, 12],
            "max_land": [3, 4],
        }
    if mode == "full":
        return {
            "cow_mid": [5, 6, 7],
            "cow_late": [7, 8, 9],
            "cow_late_day": [10, 11, 12],
            "land2_day": [8, 9, 10],
            "land2_money": [1900, 2100, 2300],
            "land3_day": [10, 11, 12],
            "land3_money": [4000, 4500, 5000],
            "berry_d8": [4, 8],
            "berry_d10": [12, 20],
            "berry_d12": [22, 38],
            "berry_late": [42, 48],
        }
    raise ValueError(mode)


def iter_cfgs(grid: dict):
    keys = list(grid.keys())
    for values in itertools.product(*(grid[k] for k in keys)):
        yield dict(zip(keys, values))


def main():
    ap = argparse.ArgumentParser(description="Sweep agent_v5 CFG")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--mode", choices=["quick", "berry-hire", "full", "land-stock", "midcash", "late-curve"], default="berry-hire")
    ap.add_argument("--quick", action="store_true", help="alias for --mode quick")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.quick:
        args.mode = "quick"
    if args.out is None:
        args.out = ROOT / "data" / f"sweep_v5_{args.mode.replace('-', '_')}.csv"

    mod = load_v5()
    base = dict(mod.CFG)
    grid = param_grid(args.mode)
    cfgs = list(iter_cfgs(grid))
    if args.limit is not None:
        cfgs = cfgs[: args.limit]

    # berry-hire grid is 2*2*3*3*3*3 = 324 — too big; subsample product by fixing hire_mid
    if args.mode == "berry-hire" and args.limit is None:
        # reduce: fix hire_late paired lightly — keep hire_early x berry x land1, hire_late in {12,14}
        grid = {
            "berry_d8": [4, 8],
            "berry_d10": [12, 20],
            "berry_d12": [22, 30, 38],
            "hire_early": [5, 6, 7],
            "hire_late": [12, 14],
            "land1_money": [1000, 1100, 1300],
        }
        cfgs = list(iter_cfgs(grid))  # 2*2*3*3*2*3 = 216 still large
        # further: coordinate-style compact grid ~36
        cfgs = []
        for berry_d8, berry_d10, berry_d12 in itertools.product([4, 8], [12, 20], [22, 30, 38]):
            for hire_early, hire_late in itertools.product([5, 6, 7], [12, 14]):
                for land1_money in [1000, 1100, 1300]:
                    # only vary land1 with default berry/hire mid combo to cut size
                    pass
        # Explicit compact set (~36)
        cfgs = []
        for berry_d8, berry_d10, berry_d12 in itertools.product([4, 8], [12, 20], [22, 38]):
            for hire_early in [5, 6, 7]:
                cfgs.append({
                    "berry_d8": berry_d8,
                    "berry_d10": berry_d10,
                    "berry_d12": berry_d12,
                    "hire_early": hire_early,
                    "hire_late": 13,
                    "land1_money": 1100,
                })
        for land1_money in [1000, 1100, 1300]:
            for hire_late in [12, 13, 14]:
                cfgs.append({
                    "berry_d8": 8,
                    "berry_d10": 20,
                    "berry_d12": 38,
                    "hire_early": 6,
                    "hire_late": hire_late,
                    "land1_money": land1_money,
                })
        # dedupe
        uniq, seen = [], set()
        for c in cfgs:
            key = tuple(sorted(c.items()))
            if key not in seen:
                seen.add(key)
                uniq.append(c)
        cfgs = uniq

    # land-stock full product is 2*2*2*3*2*2 = 96; compact ~24
    if args.mode == "land-stock" and args.limit is None:
        cfgs = []
        for land1_day, land2_day, max_land in itertools.product([7, 8], [9, 10], [3, 4]):
            cfgs.append({
                "land1_day": land1_day,
                "land2_day": land2_day,
                "max_land": max_land,
                "hire_late": 12,
                "berry_late": 42,
                "cow_offset": 0,
            })
        for cow_offset, hire_late, berry_late in itertools.product([-1, 0, 1], [11, 12], [38, 42]):
            cfgs.append({
                "land1_day": 8,
                "land2_day": 9,
                "max_land": 4,
                "hire_late": hire_late,
                "berry_late": berry_late,
                "cow_offset": cow_offset,
            })
        for cow_offset, hire_late in itertools.product([0, 1], [11, 12]):
            cfgs.append({
                "land1_day": 7,
                "land2_day": 10,
                "max_land": 3,
                "hire_late": hire_late,
                "berry_late": 42,
                "cow_offset": cow_offset,
            })
        uniq, seen = [], set()
        for c in cfgs:
            key = tuple(sorted(c.items()))
            if key not in seen:
                seen.add(key)
                uniq.append(c)
        cfgs = uniq

    # midcash full product 3*3*3*3*3 = 243; compact ~36
    if args.mode == "midcash" and args.limit is None:
        cfgs = []
        for cash_crisis, needy_fruit_thr, needy_drip_n in itertools.product(
            [150, 250, 400], [0.28, 0.32, 0.36], [3, 4, 5]
        ):
            cfgs.append({
                "cash_crisis": cash_crisis,
                "needy_fruit_thr": needy_fruit_thr,
                "needy_drip_n": needy_drip_n,
                "max_sell_orders": 5,
                "berry_buy_cap_tight": 5,
            })
        for max_sell_orders, berry_buy_cap_tight in itertools.product([4, 5, 6], [4, 5, 6]):
            cfgs.append({
                "cash_crisis": 250,
                "needy_fruit_thr": 0.32,
                "needy_drip_n": 4,
                "max_sell_orders": max_sell_orders,
                "berry_buy_cap_tight": berry_buy_cap_tight,
            })
        uniq, seen = [], set()
        for c in cfgs:
            key = tuple(sorted(c.items()))
            if key not in seen:
                seen.add(key)
                uniq.append(c)
        cfgs = uniq

    # late-curve is small: 3*2*2 = 12
    if args.mode == "late-curve" and args.limit is None:
        cfgs = list(iter_cfgs(param_grid("late-curve")))

    print(f"mode={args.mode} configs={len(cfgs)} seeds={args.seeds}")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    t0 = time.time()
    print("baseline", {k: base[k] for k in sorted(base)})
    base_stats = eval_cfg(mod, dict(base), args.seeds)
    print(f"  BASE mean={base_stats['mean']:.0f} median={base_stats['median']:.0f} {base_stats['moneys']}")
    rows.append({
        "tag": "baseline",
        **base,
        **{k: base_stats[k] for k in ("mean", "median", "min", "max")},
        "moneys": json.dumps(base_stats["moneys"]),
    })

    best = ("baseline", dict(base), base_stats)
    for i, cfg in enumerate(cfgs, 1):
        full = dict(base)
        full.update(cfg)
        if full == base:
            continue
        stats = eval_cfg(mod, full, args.seeds)
        row = {
            "tag": f"cfg{i}",
            **full,
            **{k: stats[k] for k in ("mean", "median", "min", "max")},
            "moneys": json.dumps(stats["moneys"]),
        }
        rows.append(row)
        mark = ""
        if stats["mean"] > best[2]["mean"]:
            best = (f"cfg{i}", full, stats)
            mark = " *BEST*"
        print(f"[{i}/{len(cfgs)}] mean={stats['mean']:.0f} median={stats['median']:.0f} {stats['moneys']}{mark}")

    mod.CFG.clear()
    mod.CFG.update(base)

    # CSV columns = union of keys
    fieldnames = list(rows[0].keys())
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    best_path = args.out.with_suffix(".best.json")
    best_path.write_text(
        json.dumps({"tag": best[0], "cfg": best[1], "stats": best[2], "baseline_mean": base_stats["mean"]}, indent=2),
        encoding="utf-8",
    )
    uplift = (best[2]["mean"] - base_stats["mean"]) / max(base_stats["mean"], 1.0)
    print("=" * 60)
    print(f"done in {time.time() - t0:.1f}s  wrote {args.out}")
    print(f"BEST {best[0]} mean={best[2]['mean']:.0f} uplift={uplift*100:.2f}%")
    print(f"best json -> {best_path}")


if __name__ == "__main__":
    main()
