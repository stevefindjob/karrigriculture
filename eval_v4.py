from kaggle_environments import make
from collections import Counter

path = r"c:\Users\TEMP.stevefindjob.000\Desktop\kaggriculture\main.py"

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

# Day2 gate + final vs starter
env = make("kaggriculture", debug=True, configuration={"seed": 0})
env.run([path, "starter"])
b2 = board_at(env, 2)
b12 = board_at(env, 12)
print("DAY2_GATE", b2)
print("DAY12", b12)
print("FINAL_vs_starter", env.steps[-1][0].reward, env.steps[-1][1].reward)
melon = b2[0].get("MELON", 0) if b2 else 0
wheat = b2[0].get("WHEAT", 0) if b2 else 0
cows = b2[1].get("COW", 0) if b2 else 0
print("GATE_OK", melon >= 8 and wheat >= 8 and cows >= 4, f"melon={melon} wheat={wheat} cows={cows}")

# action counts for animal care
feed = care = collect = 0
for st in env.steps:
    act = st[0].get("action") if isinstance(st[0], dict) else getattr(st[0], "action", None)
    if act is None and hasattr(st[0], "action"):
        act = st[0].action
    if not isinstance(act, dict):
        continue
    for unit in [act.get("farmer") or []] + list(act.get("hands") or []):
        if not unit:
            continue
        if unit[0] == "FEED":
            feed += 1
        elif unit[0] == "CARE":
            care += 1
        elif unit[0] == "COLLECT_FERTILIZER":
            collect += 1
print("CARE_LOOP", feed, care, collect)

# self-play 2 seeds
self_scores = []
for seed in range(2):
    e = make("kaggriculture", debug=True, configuration={"seed": seed})
    e.run([path, path])
    self_scores.append((e.steps[-1][0].reward, e.steps[-1][1].reward))
print("SELF_PLAY", self_scores)

# vs random
e = make("kaggriculture", debug=True, configuration={"seed": 1})
e.run([path, "random"])
print("VS_RANDOM", e.steps[-1][0].reward, e.steps[-1][1].reward)