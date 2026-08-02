"""Behavior cloning trainer for MacroPolicyNet."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.models import MacroPolicyNet  # noqa: E402

DATA = ROOT / "data" / "datasets" / "bc"
CKPT = ROOT / "data" / "checkpoints"


class BCDataset(Dataset):
    def __init__(self, path: Path):
        z = np.load(path)
        self.board = z["board"]
        self.global_vec = z["global_vec"]
        self.unit_actions = z["unit_actions"]
        self.unit_mask = z["unit_mask"]
        self.macro = z["macro"]
        self.day = z["day"] if "day" in z.files else np.zeros(len(self.macro), dtype=np.int64)

    def __len__(self):
        return len(self.macro)

    def __getitem__(self, idx):
        return {
            "board": torch.from_numpy(self.board[idx]),
            "global_vec": torch.from_numpy(self.global_vec[idx]),
            "unit_actions": torch.from_numpy(self.unit_actions[idx]).long(),
            "unit_mask": torch.from_numpy(self.unit_mask[idx]),
            "macro": torch.tensor(self.macro[idx]).long(),
            "day": int(self.day[idx]),
        }


def make_sampler(days: np.ndarray) -> WeightedRandomSampler:
    w = np.ones(len(days), dtype=np.float64)
    w[days >= 5] *= 1.5
    w[days >= 12] *= 1.5
    w[days >= 20] *= 1.2
    return WeightedRandomSampler(weights=torch.from_numpy(w), num_samples=len(days), replacement=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA / "bc_dataset.npz")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", type=Path, default=CKPT / "bc_policy.pt")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    CKPT.mkdir(parents=True, exist_ok=True)
    args.data.parent.mkdir(parents=True, exist_ok=True)
    if not args.data.exists():
        print(f"missing dataset {args.data}; creating synthetic smoke dataset")
        from pipeline.features import GLOBAL_DIM, N_BOARD_CH

        n = 128
        np.savez_compressed(
            args.data,
            board=np.zeros((n, N_BOARD_CH, 10, 10), dtype=np.float32),
            global_vec=np.zeros((n, GLOBAL_DIM), dtype=np.float32),
            unit_actions=np.zeros((n, 14), dtype=np.int64),
            unit_mask=np.ones((n, 14), dtype=np.float32),
            macro=np.zeros((n,), dtype=np.int64),
            day=np.random.randint(0, 30, size=(n,), dtype=np.int64),
        )

    ds = BCDataset(args.data)
    sampler = make_sampler(ds.day)
    loader = DataLoader(ds, batch_size=args.batch, sampler=sampler)
    device = torch.device(args.device)
    model = MacroPolicyNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model.train()
    for ep in range(args.epochs):
        total = 0.0
        n = 0
        for batch in loader:
            board = batch["board"].to(device)
            g = batch["global_vec"].to(device)
            ua = batch["unit_actions"].to(device)
            um = batch["unit_mask"].to(device)
            macro = batch["macro"].to(device)
            loss, _parts = model.bc_loss(board, g, ua, um, macro)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            n += 1
        print(f"epoch {ep+1}/{args.epochs} loss={total / max(n,1):.4f}")

    payload = {
        "model": model.state_dict(),
        "meta": {"arch": "MacroPolicyNet", "epochs": args.epochs},
    }
    torch.save(payload, args.out)
    print(f"saved {args.out}")
    (args.out.with_suffix(".json")).write_text(json.dumps(payload["meta"], indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
