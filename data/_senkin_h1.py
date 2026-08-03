import json
from pathlib import Path
from collections import Counter, defaultdict

CHECK = [5, 8, 10, 12, 15, 20, 25, 28]
FILES = [
    r"c:\Users\lvdiy\Downloads\89524757.json",
    r"c:\Users\lvdiy\Downloads\89536823.json",
    r"c:\Users\lvdiy\Downloads\89537381.json",
    r"c:\Users\lvdiy\Downloads\89537943.json",
    r"c:\Users\lvdiy\Downloads\89538510.json",
]


def board(tiles):
    p = Counter()
    a = Counter()
    for row in tiles:
        for t in row:
            if isinstance(t, dict):
                if t.get("kind") == "PLANT":
                    p[t.get("crop")] += 1
                elif t.get("animal"):
                    a[t.get("animal")] += 1
    return p, a


agg = defaultdict(list)
for f in FILES:
    d = json.loads(Path(f).read_text(encoding="utf-8"))
    agents = [a["Name"] for a in d["info"]["Agents"]]
    for t, st in enumerate(d["steps"]):
        obs = st[0]["observation"]
        day = obs["day"]
        hour = obs["hour"]
        if day in CHECK and hour == 1:
            for pid in (0, 1):
                if "senkin" not in agents[pid].lower():
                    continue
                if d["rewards"][pid] < 95000:
                    continue
                farm = obs["farms"][pid]
                plants, anims = board(farm["tiles"])
                priv = st[pid]["observation"].get("private") or {}
                shed = priv.get("shed") or {}
                agg[day].append(
                    {
                        "cash": farm["money"],
                        "hands": len(farm.get("hands") or []),
                        "land": len(farm.get("unlocked_quadrants") or []),
                        "cows": anims.get("COW", 0),
                        "sheep": anims.get("SHEEP", 0),
                        "berry": plants.get("STRAWBERRY", 0),
                        "melon": plants.get("MELON", 0),
                        "wheat_board": plants.get("WHEAT", 0),
                        "wheat_shed": shed.get("WHEAT", 0),
                    }
                )

print("SENKIN hour=1 snapshots")
for day in CHECK:
    rows = agg[day]
    n = len(rows)
    if not n:
        continue

    def avg(k, rows=rows):
        return sum(r[k] for r in rows) / n

    print(
        f"d{day} n={n}: cash={avg('cash'):.0f} H={avg('hands'):.1f} L={avg('land'):.1f} "
        f"C={avg('cows'):.1f} S={avg('sheep'):.1f} berry={avg('berry'):.1f} "
        f"melon={avg('melon'):.1f} wB={avg('wheat_board'):.1f} wS={avg('wheat_shed'):.1f}"
    )

# Also compare end rewards table
print("\nEnd cash by episode/player:")
for f in FILES:
    d = json.loads(Path(f).read_text(encoding="utf-8"))
    info = d["info"]
    print(info["EpisodeId"], info["TeamNames"], d["rewards"])
