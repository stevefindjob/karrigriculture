import json
from pathlib import Path
from collections import Counter, defaultdict

def analyze(path, label):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    steps = data["steps"]
    rewards = data.get("rewards")
    info = data.get("info", {})
    print("=" * 70)
    print(label)
    print("episode", info.get("EpisodeId"), "teams", info.get("TeamNames"), "agents", info.get("Agents"))
    print("final rewards", rewards, "statuses", data.get("statuses"))

    act_counts = [Counter(), Counter()]
    market_counts = [Counter(), Counter()]
    crop_planted = [Counter(), Counter()]
    hire_days = [defaultdict(int), defaultdict(int)]
    land_buys = [0, 0]
    animal_buys = [Counter(), Counter()]
    seed_buys = [Counter(), Counter()]
    sells = [Counter(), Counter()]
    max_hands = [0, 0]
    money_end = [None, None]
    day_snapshots = {}

    for t, st in enumerate(steps):
        obs0 = st[0].get("observation", {}) if isinstance(st[0], dict) else {}
        farms = obs0.get("farms", [])
        day = obs0.get("day", t // 24)
        hour = obs0.get("hour", t % 24)
        for pid in (0, 1):
            act = st[pid].get("action") if isinstance(st[pid], dict) else None
            if isinstance(act, dict):
                fa = act.get("farmer") or ["PASS"]
                if isinstance(fa, list) and fa:
                    act_counts[pid][fa[0]] += 1
                    if fa[0] == "PLANT" and len(fa) > 1:
                        crop_planted[pid][fa[1]] += 1
                for ha in act.get("hands") or []:
                    if isinstance(ha, list) and ha:
                        act_counts[pid][ha[0]] += 1
                        if ha[0] == "PLANT" and len(ha) > 1:
                            crop_planted[pid][ha[1]] += 1
                for m in act.get("market") or []:
                    if isinstance(m, list) and m:
                        market_counts[pid][m[0]] += 1
                        if m[0] == "HIRE":
                            hire_days[pid][day] += 1
                        elif m[0] == "BUY_LAND":
                            land_buys[pid] += 1
                        elif m[0] == "BUY_ANIMAL" and len(m) > 1:
                            animal_buys[pid][m[1]] += 1
                        elif m[0] == "BUY_SEED" and len(m) > 1:
                            seed_buys[pid][m[1]] += m[2] if len(m) > 2 else 1
                        elif m[0] == "SELL" and len(m) > 1:
                            sells[pid][m[1]] += m[2] if len(m) > 2 else 1
            if farms and pid < len(farms):
                max_hands[pid] = max(max_hands[pid], len(farms[pid].get("hands", [])))
                if t == len(steps) - 1:
                    money_end[pid] = farms[pid]["money"]

        if (hour == 0 and day in (0, 1, 2, 3, 5, 8, 10, 12, 15, 20, 25, 29)) or t == len(steps) - 1:
            if farms:
                snap = []
                for pid in (0, 1):
                    f = farms[pid]
                    tiles = f["tiles"]
                    plants = Counter(); anims = Counter(); weeds = empty = 0
                    for row in tiles:
                        for tile in row:
                            if tile is None: empty += 1
                            elif isinstance(tile, dict):
                                if tile.get("kind") == "PLANT": plants[tile.get("crop")] += 1
                                elif tile.get("kind") == "WEED": weeds += 1
                                elif tile.get("animal"): anims[tile.get("animal")] += 1
                    snap.append({
                        "money": f["money"], "hands": len(f.get("hands", [])),
                        "unlocked": list(f.get("unlocked_quadrants", [])),
                        "plants": dict(plants), "animals": dict(anims),
                        "empty": empty, "weeds": weeds,
                    })
                key = f"end" if t == len(steps) - 1 else f"d{day}"
                day_snapshots[key] = snap

    for pid in (0, 1):
        print(f"\n--- Player {pid} money={money_end[pid]} max_hands={max_hands[pid]} land_buys={land_buys[pid]} ---")
        print("animal buys", dict(animal_buys[pid]))
        print("top actions", act_counts[pid].most_common(15))
        print("market", dict(market_counts[pid]))
        print("seeds bought", dict(seed_buys[pid]))
        print("plants", dict(crop_planted[pid]))
        print("sells", dict(sells[pid]))
        print("hires d0-14", [hire_days[pid].get(d, 0) for d in range(15)], "total", sum(hire_days[pid].values()))

    print("\nBoard snapshots:")
    for k in sorted(day_snapshots, key=lambda x: 999 if x == "end" else int(x[1:])):
        for pid, snap in enumerate(day_snapshots[k]):
            print(f"  {k} P{pid}: ${snap['money']:.0f} hands={snap['hands']} land={snap['unlocked']} plants={snap['plants']} animals={snap['animals']} empty={snap['empty']} weeds={snap['weeds']}")

analyze(r"c:\Users\TEMP.stevefindjob.000\Downloads\89308205.json", "TOP 89308205")
our = Path(r"c:\Users\TEMP.stevefindjob.000\Desktop\kaggriculture\replays\episode-89313535-replay.json")
old = Path(r"c:\Users\TEMP.stevefindjob.000\Desktop\kaggriculture\replays\episode-89284146-replay.json")
if our.exists():
    analyze(str(our), "OUR V2 89313535")
elif old.exists():
    analyze(str(old), "OUR OLD 89284146")
else:
    print("No local our-replay yet")