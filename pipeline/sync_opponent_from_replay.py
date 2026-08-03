"""Merge replay checkpoint/sell stats into data/opponent_cadence.json and refresh opponent.

Examples:
  .\\.venv\\Scripts\\python.exe pipeline/sync_opponent_from_replay.py --replay path/to/89547372.json
  .\\.venv\\Scripts\\python.exe pipeline/sync_opponent_from_replay.py --episode 89547372
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CADENCE_PATH = ROOT / "data" / "opponent_cadence.json"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _board_at(steps, day: int, pid: int) -> dict:
    for st in steps:
        # kaggle replay format varies; support env.steps-like and raw JSON
        obs = st[0]["observation"] if isinstance(st, list) else st.get("observation") or st
        if isinstance(obs, list):
            # simultaneous: take player view from step entry
            return {}
        day_v = obs.get("day")
        hour_v = obs.get("hour", 0)
        if day_v == day and hour_v == 0:
            farms = obs.get("farms") or []
            if pid >= len(farms):
                return {}
            f = farms[pid]
            plants, anims = Counter(), Counter()
            for row in f.get("tiles") or []:
                for tile in row:
                    if not isinstance(tile, dict):
                        continue
                    if tile.get("kind") == "PLANT":
                        plants[tile.get("crop")] += 1
                    elif tile.get("animal"):
                        anims[tile.get("animal")] += 1
            return {
                "L": len(f.get("unlocked_quadrants") or []),
                "C": anims.get("COW", 0) + int(f.get("cows", 0) or 0),
                "S": anims.get("SHEEP", 0) + int(f.get("sheep", 0) or 0),
                "B": plants.get("STRAWBERRY", 0),
                "M": plants.get("MELON", 0),
                "cash": float(f.get("money", 0) or 0),
            }
    return {}


def _sells_from_replay(data: dict, pid: int) -> Counter:
    tot = Counter()
    # Official episode JSON often has steps[i][pid].action
    steps = data.get("steps") or []
    for st in steps:
        if not isinstance(st, list) or pid >= len(st):
            continue
        act = st[pid].get("action") if isinstance(st[pid], dict) else None
        if not act or not isinstance(act, dict):
            continue
        for od in act.get("market") or []:
            if od and od[0] == "SELL":
                tot[od[1]] += int(od[2])
    return tot


def _winner_pid(data: dict) -> int:
    rewards = data.get("rewards")
    if isinstance(rewards, list) and len(rewards) >= 2:
        return 0 if (rewards[0] or 0) >= (rewards[1] or 0) else 1
    # fallback: last step money
    steps = data.get("steps") or []
    if not steps:
        return 0
    last = steps[-1]
    if isinstance(last, list) and len(last) >= 2:
        def money(i):
            obs = last[i].get("observation") if isinstance(last[i], dict) else {}
            farms = (obs or {}).get("farms") or []
            if i < len(farms):
                return farms[i].get("money", 0)
            return 0
        return 0 if money(0) >= money(1) else 1
    return 0


def extract(path: Path) -> dict:
    data = _load_json(path)
    # unwrap {info, rewards, steps, ...}
    pid = _winner_pid(data)
    steps = data.get("steps") or []
    out = {
        "episode": path.stem,
        "pid": pid,
        "snaps": {},
        "sells": dict(_sells_from_replay(data, pid)),
    }
    for d in (5, 8, 10, 12, 15, 20):
        # try both player indices if structure odd
        snap = _board_at(steps, d, pid)
        if not snap and isinstance(steps, list) and steps:
            # alternate: observation nested under list entries differently
            pass
        out["snaps"][str(d)] = snap
    return out


def merge_cadence(old: dict, extracted: dict) -> dict:
    cad = dict(old) if old else {}
    eps = list(cad.get("source_episodes") or [])
    ep = str(extracted.get("episode"))
    if ep and ep not in eps:
        eps.append(ep)
    cad["source_episodes"] = eps
    cad["synced_at"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

    targets = dict(cad.get("targets") or {})
    snaps = extracted.get("snaps") or {}
    for key, day in (("d8", "8"), ("d10", "10"), ("d15", "15")):
        s = snaps.get(day) or {}
        cur = dict(targets.get(key) or {})
        for f in ("L", "C", "S", "B", "M"):
            if f in s and s[f] is not None:
                cur[f] = max(int(cur.get(f, 0) or 0), int(s[f]))
        if "cash" in s and s["cash"] is not None:
            cur["cash_min"] = max(float(cur.get("cash_min", 0) or 0), float(s["cash"]))
        targets[key] = cur
    targets["max_land"] = min(3, int(targets.get("max_land", 3) or 3))
    # if d15 L observed >=3 keep 3
    if (snaps.get("15") or {}).get("L"):
        targets["max_land"] = min(3, int((snaps.get("15") or {}).get("L") or 3))
    cad["targets"] = targets

    sells = dict(cad.get("sell_targets") or {})
    for k, v in (extracted.get("sells") or {}).items():
        if k in ("WHEAT", "STRAWBERRY", "WOOL", "MELON", "MILK", "FERTILIZER"):
            sells[k] = max(int(sells.get(k, 0) or 0), int(v))
    cad["sell_targets"] = sells

    cfg = dict(cad.get("cfg_overrides") or {})
    cfg["max_land"] = 3
    cfg["land3_day"] = 99
    # sheep pressure from d10 S
    d10s = int((snaps.get("10") or {}).get("S") or 0)
    if d10s >= 4:
        cfg["berry_d8"] = max(int(cfg.get("berry_d8", 4) or 4), 8)
        cfg["berry_d10"] = max(int(cfg.get("berry_d10", 20) or 20), 20)
    d15b = int((snaps.get("15") or {}).get("B") or 0)
    if d15b:
        cfg["berry_late"] = max(int(cfg.get("berry_late", 38) or 38), min(48, d15b))
    cfg["max_sell_orders"] = max(int(cfg.get("max_sell_orders", 6) or 6), 6)
    cfg["melon_mid_cap"] = max(int(cfg.get("melon_mid_cap", 10) or 10), 10)
    cad["cfg_overrides"] = cfg
    notes = cad.get("notes") or ""
    cad["notes"] = (notes + f" | merged {ep}").strip(" |")
    return cad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", type=Path, action="append", default=[])
    ap.add_argument("--episode", action="append", default=[], help="look under data/replays or Downloads")
    args = ap.parse_args()

    paths: list[Path] = list(args.replay)
    for ep in args.episode:
        candidates = [
            ROOT / "data" / "replays" / f"{ep}.json",
            Path.home() / "Downloads" / f"{ep}.json",
        ]
        hit = next((p for p in candidates if p.exists()), None)
        if not hit:
            raise SystemExit(f"episode {ep} not found in data/replays or Downloads")
        paths.append(hit)
    if not paths:
        raise SystemExit("pass --replay PATH and/or --episode ID")

    old = _load_json(CADENCE_PATH) if CADENCE_PATH.exists() else {}
    cad = old
    for p in paths:
        ext = extract(p)
        cad = merge_cadence(cad, ext)
        print(f"merged {p.name}: sells={ext.get('sells')} d15={ext.get('snaps', {}).get('15')}")

    CADENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CADENCE_PATH.write_text(json.dumps(cad, indent=2), encoding="utf-8")
    print(f"wrote {CADENCE_PATH}")
    print("Reload opponent via: agents/opponent_meta.py (reads cadence on import)")


if __name__ == "__main__":
    main()
