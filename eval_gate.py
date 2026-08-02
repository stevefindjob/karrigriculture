"""Evaluation gate: Day2 melon/wheat/cow checks + matchup scores."""
from __future__ import annotations

import argparse
import importlib.util
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_agent(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if hasattr(mod, "agent"):
        return mod.agent
    raise RuntimeError(f"no agent() in {path}")


def board_at(env, day, pid=0):
    for st in env.steps:
        obs = st[0].observation
        if obs["day"] == day and obs["hour"] == 0:
            f = obs["farms"][pid]
            plants, anims = Counter(), Counter()
            for row in f["tiles"]:
                for tile in row:
                    if isinstance(tile, dict):
                        if tile.get("kind") == "PLANT":
                            plants[tile.get("crop")] += 1
                        elif tile.get("animal"):
                            anims[tile.get("animal")] += 1
            return dict(plants), dict(anims), f["money"], list(f.get("unlocked_quadrants", []))
    return None


def run_match(agent_path: Path, opponent: str, seed: int):
    from kaggle_environments import make

    agent = load_agent(agent_path)
    if opponent == "starter":
        opp = "starter"
    elif opponent == "self":
        opp = agent
    else:
        opp = load_agent(Path(opponent))
    env = make("kaggriculture", debug=False, configuration={"seed": seed})
    env.run([agent, opp])
    r0 = env.steps[-1][0].reward
    r1 = env.steps[-1][1].reward
    b2 = board_at(env, 2, 0)
    return {
        "seed": seed,
        "reward0": r0,
        "reward1": r1,
        "day2": b2,
        "money_end": env.steps[-1][0].observation["farms"][0]["money"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", type=Path, default=ROOT / "agents" / "hybrid_agent.py")
    ap.add_argument("--opponent", default="starter")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    results = []
    for s in args.seeds:
        print(f"running seed={s} ...")
        res = run_match(args.agent, args.opponent, s)
        results.append(res)
        b2 = res["day2"]
        if b2:
            plants, anims, money, unlocked = b2
            melon = plants.get("MELON", 0)
            wheat = plants.get("WHEAT", 0)
            cows = anims.get("COW", 0)
            gate = melon >= 8 and wheat >= 8 and cows >= 4
            print(f"  DAY2_GATE {gate} melon={melon} wheat={wheat} cows={cows} money={money}")
        print(f"  FINAL rewards={res['reward0']},{res['reward1']} money_end={res['money_end']}")

    wins = sum(1 for r in results if (r["reward0"] or 0) > (r["reward1"] or 0))
    print(f"wins_vs_opp={wins}/{len(results)}")


if __name__ == "__main__":
    main()
