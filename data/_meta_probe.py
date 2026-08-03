"""Starter gate + sell dashboard vs senkin meta (89547372).

Usage:
  .\\.venv\\Scripts\\python.exe data\\_meta_probe.py
"""
from __future__ import annotations

import importlib.util
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kaggle_environments import make

# Baseline a52269f vs starter (plan table) and senkin episode 89547372
BASELINE = {"WHEAT": 126, "STRAWBERRY": 144, "WOOL": 84, "MELON": 60}
SENKIN = {"WHEAT": 855, "STRAWBERRY": 309, "WOOL": 190, "MELON": 123}
GATE_MEAN = 90_000
GATE_GE35 = 4


def load_agent(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.agent


def board_counts(farm):
    plants, anims = Counter(), Counter()
    for row in farm["tiles"]:
        for tile in row:
            if not isinstance(tile, dict):
                continue
            if tile.get("kind") == "PLANT":
                plants[tile.get("crop")] += 1
            elif tile.get("animal"):
                anims[tile.get("animal")] += 1
    return plants, anims


def snap_at(env, day, pid=0):
    for st in env.steps:
        obs = st[0].observation
        if obs["day"] == day and obs["hour"] == 0:
            f = obs["farms"][pid]
            plants, anims = board_counts(f)
            return {
                "B": plants.get("STRAWBERRY", 0),
                "M": plants.get("MELON", 0),
                "C": anims.get("COW", 0) + int(f.get("cows", 0) or 0),
                "S": anims.get("SHEEP", 0) + int(f.get("sheep", 0) or 0),
                "L": len(f.get("unlocked_quadrants", [])),
                "cash": f["money"],
            }
    return {}


def sell_totals(env, pid=0):
    tot = Counter()
    for st in env.steps:
        act = st[pid].action
        if not act or not isinstance(act, dict):
            continue
        for od in act.get("market") or []:
            if od and od[0] == "SELL":
                tot[od[1]] += int(od[2])
    return tot


def run(seed: int):
    agent = load_agent(ROOT / "agent_v5.py")
    env = make("kaggriculture", debug=False, configuration={"seed": seed})
    env.run([agent, "starter"])
    r0 = env.steps[-1][0].reward
    snaps = {d: snap_at(env, d) for d in (5, 8, 10, 15)}
    return r0, snaps, sell_totals(env, 0)


def main():
    scores, bs, sell_sums = [], [], Counter()
    print("=== agent_v5 vs starter (meta dashboard) ===")
    for s in range(5):
        r, snaps, sells = run(s)
        scores.append(r)
        b15 = snaps.get(15, {}).get("B", 0)
        bs.append(b15)
        sell_sums.update(sells)
        d5, d8, d10, d15 = (snaps.get(d, {}) for d in (5, 8, 10, 15))
        print(
            f"seed{s} score={r:.0f} d15B={b15} | "
            f"d5 cash={d5.get('cash')} S={d5.get('S')} | "
            f"d8 cash={d8.get('cash')} S={d8.get('S')} B={d8.get('B')} | "
            f"d10 S={d10.get('S')} B={d10.get('B')} | "
            f"d15 L={d15.get('L')} C={d15.get('C')} S={d15.get('S')} M={d15.get('M')} cash={d15.get('cash')}"
        )
        print(f"       sells W={sells.get('WHEAT',0)} B={sells.get('STRAWBERRY',0)} wool={sells.get('WOOL',0)} melon={sells.get('MELON',0)}")

    mean = sum(scores) / 5
    ge35 = sum(1 for b in bs if b >= 35)
    gate_ok = mean >= GATE_MEAN and ge35 >= GATE_GE35
    print(f"\nGATE mean={mean:.0f} (need>={GATE_MEAN}) ge35={ge35}/5 (need>={GATE_GE35}) B={bs} -> {'PASS' if gate_ok else 'FAIL'}")
    print("\nSELL avg | local | a52269f | senkin | vs-base | vs-meta")
    for k in ("WHEAT", "STRAWBERRY", "WOOL", "MELON"):
        avg = sell_sums[k] / 5
        print(
            f"  {k:11} {avg:6.0f} | {BASELINE[k]:6} | {SENKIN[k]:6} | "
            f"{avg - BASELINE[k]:+6.0f} | {avg - SENKIN[k]:+6.0f}"
        )


if __name__ == "__main__":
    main()
