"""Small grid sweep over agent_v5 CFG knobs (land + cows + berry).

Example:
  .\\.venv\\Scripts\\python.exe pipeline\\sweep_v5.py --seeds 0 1 2 --quick
  .\\.venv\\Scripts\\python.exe pipeline\\sweep_v5.py --seeds 0 1 2 3 4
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

    mod.CFG.clear()
    mod.CFG.update(cfg)
    moneys = []
    for seed in seeds:
        env = make("kaggriculture", debug=False, configuration={"seed": seed})
        if opponent == "starter":
            opp = "starter"
        else:
            raise ValueError(opponent)
        env.run([mod.agent, opp])
        moneys.append(float(env.steps[-1][0].observation["farms"][0]["money"]))
    return {
        "mean": statistics.mean(moneys),
        "median": statistics.median(moneys),
        "min": min(moneys),
        "max": max(moneys),
        "moneys": moneys,
    }


def param_grid(quick: bool):
    if quick:
        # ~36 configs: land + cow only
        return {
            "cow_mid": [5, 6, 7],
            "cow_late": [7, 8],
            "cow_late_day": [12],
            "land2_day": [8, 9, 10],
            "land2_money": [2100],
            "land3_day": [11, 12],
            "land3_money": [4500],
            "berry_d8": [8],
            "berry_d10": [20],
            "berry_d12": [38],
            "berry_late": [48],
        }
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


def iter_cfgs(grid: dict):
    keys = list(grid.keys())
    for values in itertools.product(*(grid[k] for k in keys)):
        yield dict(zip(keys, values))


def main():
    ap = argparse.ArgumentParser(description="Sweep agent_v5 CFG")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--quick", action="store_true", help="smaller grid")
    ap.add_argument("--limit", type=int, default=None, help="max configs to try")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "sweep_v5_results.csv")
    args = ap.parse_args()

    mod = load_v5()
    base = dict(mod.CFG)
    grid = param_grid(args.quick)
    cfgs = list(iter_cfgs(grid))
    if args.limit is not None:
        cfgs = cfgs[: args.limit]

    print(f"configs={len(cfgs)} seeds={args.seeds}")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    t0 = time.time()
    # Always include current baseline first
    baseline_cfg = dict(base)
    print("baseline", baseline_cfg)
    base_stats = eval_cfg(mod, baseline_cfg, args.seeds)
    print(f"  BASE mean={base_stats['mean']:.0f} median={base_stats['median']:.0f} {base_stats['moneys']}")
    rows.append({"tag": "baseline", **baseline_cfg, **{k: base_stats[k] for k in ("mean", "median", "min", "max")}, "moneys": json.dumps(base_stats["moneys"])})

    best = ("baseline", baseline_cfg, base_stats)
    for i, cfg in enumerate(cfgs, 1):
        # skip exact baseline duplicate
        if cfg == baseline_cfg:
            continue
        stats = eval_cfg(mod, cfg, args.seeds)
        row = {"tag": f"cfg{i}", **cfg, **{k: stats[k] for k in ("mean", "median", "min", "max")}, "moneys": json.dumps(stats["moneys"])}
        rows.append(row)
        mark = ""
        if stats["mean"] > best[2]["mean"]:
            best = (f"cfg{i}", cfg, stats)
            mark = " *BEST*"
        print(f"[{i}/{len(cfgs)}] mean={stats['mean']:.0f} median={stats['median']:.0f} {stats['moneys']}{mark}")

    # restore baseline CFG in module
    mod.CFG.clear()
    mod.CFG.update(base)

    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    best_path = args.out.with_suffix(".best.json")
    best_path.write_text(json.dumps({"tag": best[0], "cfg": best[1], "stats": best[2]}, indent=2), encoding="utf-8")
    elapsed = time.time() - t0
    print("=" * 60)
    print(f"done in {elapsed:.1f}s  wrote {args.out}")
    print(f"BEST {best[0]} mean={best[2]['mean']:.0f} cfg={best[1]}")
    print(f"best json -> {best_path}")


if __name__ == "__main__":
    main()
