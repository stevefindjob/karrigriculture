"""Parse replays into BC samples with optional private reconstruction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pipeline.features import (
    encode_board,
    encode_global,
    infer_macro_intent,
    pack_sample,
    unit_op_id,
)

ROOT = Path(__file__).resolve().parents[2]
REPLAY_DIR = ROOT / "data" / "replays"
OUT_DIR = ROOT / "data" / "datasets" / "bc"


def _step_obs(step_entry: dict, pid: int) -> dict:
    if not isinstance(step_entry, dict):
        return {}
    obs = step_entry.get("observation") or {}
    # Some replays nest shared farms under player 0 only
    return obs


def _get_action(step_entry: dict) -> dict | None:
    if not isinstance(step_entry, dict):
        return None
    act = step_entry.get("action")
    return act if isinstance(act, dict) else None


def choose_focus_player(replay: dict) -> int:
    rewards = replay.get("rewards") or [0, 0]
    try:
        if rewards[0] is None and rewards[1] is None:
            return 0
        if rewards[0] is None:
            return 1
        if rewards[1] is None:
            return 0
        return 0 if float(rewards[0]) >= float(rewards[1]) else 1
    except (TypeError, ValueError):
        return 0


class PrivateReconstructor:
    """Track seeds/shed approx from market + plant/harvest actions."""

    def __init__(self):
        self.seeds = {"WHEAT": 0, "CARROT": 0, "TOMATO": 0, "STRAWBERRY": 0, "MELON": 0}
        self.shed: dict[str, int] = {}

    def observe_private(self, private: dict | None):
        if not private:
            return
        if private.get("seeds"):
            self.seeds.update({k: int(v) for k, v in private["seeds"].items()})
        if private.get("shed"):
            self.shed = {k: int(v) for k, v in private["shed"].items()}

    def apply_action(self, action: dict | None):
        if not action:
            return
        for m in action.get("market") or []:
            if not isinstance(m, list) or not m:
                continue
            op = m[0]
            if op == "BUY_SEED" and len(m) >= 3:
                self.seeds[m[1]] = self.seeds.get(m[1], 0) + int(m[2])
            elif op == "BUY_ANIMAL" and len(m) >= 3:
                self.shed[m[1]] = self.shed.get(m[1], 0) + int(m[2])
            elif op == "BUY_PRODUCT" and len(m) >= 3:
                self.shed[m[1]] = self.shed.get(m[1], 0) + int(m[2])
            elif op == "SELL" and len(m) >= 3:
                self.shed[m[1]] = max(0, self.shed.get(m[1], 0) - int(m[2]))
        fa = action.get("farmer") or ["PASS"]
        hands = action.get("hands") or []
        for a in [fa, *hands]:
            if not isinstance(a, list) or not a:
                continue
            if a[0] == "PLANT" and len(a) > 1:
                c = a[1]
                self.seeds[c] = max(0, self.seeds.get(c, 0) - 1)

    def as_private(self) -> dict:
        return {"seeds": dict(self.seeds), "shed": dict(self.shed), "inventories": []}


def parse_replay(path: Path, stride: int = 1) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    steps = data.get("steps") or []
    if not steps:
        return []
    pid = choose_focus_player(data)
    recon = PrivateReconstructor()
    samples = []
    for t, st in enumerate(steps):
        if t % stride != 0:
            # still apply action for reconstruction continuity
            if isinstance(st, list) and pid < len(st):
                act = _get_action(st[pid])
                recon.apply_action(act)
            continue
        if not isinstance(st, list) or pid >= len(st):
            continue
        entry = st[pid]
        obs = _step_obs(entry, pid)
        if not obs or "farms" not in obs:
            # shared obs sometimes only on index 0
            obs0 = _step_obs(st[0], 0) if st else {}
            if "farms" in obs0:
                obs = dict(obs0)
                obs["player"] = pid
            else:
                continue
        private = None
        if isinstance(entry, dict):
            private = (entry.get("observation") or {}).get("private")
        if private:
            recon.observe_private(private)
        priv = private or recon.as_private()
        me = obs["farms"][pid]
        day = int(obs.get("day", t // 24))
        board = encode_board(me["tiles"], me.get("farmer", [0, 0]), me.get("hands", []), day)
        glob = encode_global(obs, pid, priv)
        action = _get_action(entry)
        unit_ids = [unit_op_id(action.get("farmer") if action else None)]
        for ha in (action.get("hands") if action else None) or []:
            unit_ids.append(unit_op_id(ha))
        # pad to current hand count
        n_units = 1 + len(me.get("hands", []))
        while len(unit_ids) < n_units:
            unit_ids.append(unit_op_id(["PASS"]))
        macro = infer_macro_intent(action, day)
        sample = pack_sample(board, glob, unit_ids[:n_units], macro)
        sample["day"] = day
        sample["episode"] = path.stem
        sample["player"] = pid
        samples.append(sample)
        recon.apply_action(action)
    return samples


def export_dataset(replay_dir: Path = REPLAY_DIR, out_dir: Path = OUT_DIR, stride: int = 2, limit: int | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(replay_dir.glob("*.json"))
    if limit is not None:
        files = files[:limit]
    all_samples: list[dict] = []
    for fp in files:
        try:
            samples = parse_replay(fp, stride=stride)
            all_samples.extend(samples)
            print(f"parsed {fp.name}: {len(samples)} samples")
        except Exception as e:  # noqa: BLE001
            print(f"fail {fp.name}: {e}")
    if not all_samples:
        print("no samples; writing empty placeholder meta")
        meta = {"n": 0, "files": 0}
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return
    # stack arrays
    boards = np.stack([s["board"] for s in all_samples], axis=0)
    globals_ = np.stack([s["global"] for s in all_samples], axis=0)
    unit_actions = np.stack([s["unit_actions"] for s in all_samples], axis=0)
    unit_mask = np.stack([s["unit_mask"] for s in all_samples], axis=0)
    macros = np.asarray([s["macro"] for s in all_samples], dtype=np.int64)
    days = np.asarray([s["day"] for s in all_samples], dtype=np.int64)
    np.savez_compressed(
        out_dir / "bc_dataset.npz",
        board=boards,
        global_vec=globals_,
        unit_actions=unit_actions,
        unit_mask=unit_mask,
        macro=macros,
        day=days,
    )
    meta = {"n": int(len(all_samples)), "files": len(files), "stride": stride}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {out_dir / 'bc_dataset.npz'} n={meta['n']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay-dir", type=Path, default=REPLAY_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    export_dataset(args.replay_dir, args.out_dir, stride=args.stride, limit=args.limit)


if __name__ == "__main__":
    main()
