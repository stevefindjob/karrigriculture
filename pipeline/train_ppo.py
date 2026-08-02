"""PPO self-play scaffold with macro action space and shaped rewards."""
from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.features import (  # noqa: E402
    GLOBAL_DIM,
    MACRO_INTENTS,
    N_BOARD_CH,
    encode_board,
    encode_global,
)
from agents.hybrid_agent import merge_market  # noqa: E402
from agents.micro_executor import build_expansion_market, execute_units, plant_order_for_macro  # noqa: E402
from pipeline.quant.market_bot import market_orders, style_from_macro  # noqa: E402

CKPT = ROOT / "data" / "checkpoints"


@dataclass
class StepInfo:
    money: float
    harvest_like: int
    care_ok: int
    wasted: int
    deaths: int


def _count_flags(farm) -> tuple[int, int, int]:
    harvest_like = care_ok = deaths = 0
    for row in farm["tiles"]:
        for t in row:
            if not isinstance(t, dict):
                continue
            if t.get("kind") == "WEED":
                deaths += 1
            if t.get("yield_units", 0) > 0:
                harvest_like += 1
            if t.get("animal") and t.get("fed_today") and t.get("cared_today"):
                care_ok += 1
    return harvest_like, care_ok, deaths


class MacroKagEnv:
    """Thin wrapper around kaggle_environments with discrete macro actions."""

    def __init__(self, opponent="starter", seed: int | None = 0, max_steps: int = 720):
        from kaggle_environments import make

        self.env = make("kaggriculture", debug=False, configuration={"seed": seed} if seed is not None else {})
        self.opponent = opponent
        self.max_steps = max_steps
        self.pid = 0
        self.prev: StepInfo | None = None
        self.trainer = None  # set externally: callable obs->action for self

    def reset(self):
        self.env.reset()
        # run with trainer vs opponent via manual stepping
        state = self.env.state
        obs = state[0].observation
        obs = self._obs_dict(obs, 0)
        self.prev = self._info(obs)
        board = encode_board(obs["farms"][0]["tiles"], obs["farms"][0]["farmer"], obs["farms"][0].get("hands", []), int(obs.get("day", 0)))
        glob = encode_global(obs, 0, obs.get("private"))
        return {"board": board, "global": glob}, {}

    def _obs_dict(self, obs, pid):
        # Convert Struct-like to dict-ish access; kaggle Struct supports dict ops
        return obs

    def _info(self, obs) -> StepInfo:
        farm = obs["farms"][self.pid]
        h, c, d = _count_flags(farm)
        return StepInfo(money=float(farm["money"]), harvest_like=h, care_ok=c, wasted=0, deaths=d)

    def action_from_macro(self, obs, macro_idx: int):
        macro = MACRO_INTENTS[int(macro_idx) % len(MACRO_INTENTS)]
        style = style_from_macro(macro)
        plant_order = plant_order_for_macro(macro, int(obs.get("day", 0)))
        farmer, hands = execute_units(obs, plant_order=plant_order)
        expand, _ = build_expansion_market(obs, macro=macro)
        q = market_orders(obs, obs["player"], obs["private"], style=style)
        market = merge_market(q, expand)
        return {"farmer": farmer, "hands": hands, "market": market}

    def step(self, macro_idx: int):
        state = self.env.state
        obs0 = state[0].observation
        obs0["player"] = 0
        act0 = self.action_from_macro(obs0, macro_idx)

        # opponent
        if callable(self.opponent):
            obs1 = state[1].observation
            obs1["player"] = 1
            act1 = self.opponent(obs1)
        elif self.opponent == "starter":
            act1 = {"farmer": ["PASS"], "hands": [], "market": []}
        else:
            # load agent_v4
            import importlib.util

            spec = importlib.util.spec_from_file_location("agent_v4", ROOT / "agent_v4.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            obs1 = state[1].observation
            obs1["player"] = 1
            act1 = mod.agent(obs1)

        self.env.step([act0, act1])
        done = self.env.done
        obs = self.env.state[0].observation
        obs["player"] = 0
        info = self._info(obs)
        reward = (
            (info.money - self.prev.money)
            + 0.5 * max(0, info.harvest_like - self.prev.harvest_like)
            + 0.2 * max(0, info.care_ok - self.prev.care_ok)
            - 0.05 * max(0, info.deaths - self.prev.deaths)
        )
        if done:
            reward += 0.001 * info.money
        self.prev = info
        board = encode_board(obs["farms"][0]["tiles"], obs["farms"][0]["farmer"], obs["farms"][0].get("hands", []), int(obs.get("day", 0)))
        glob = encode_global(obs, 0, obs.get("private"))
        return {"board": board, "global": glob}, float(reward), bool(done), False, {"money": info.money}


def ppo_smoke(steps: int = 64, seed: int = 0):
    """Minimal PPO-like update smoke test (not full industrial PPO)."""
    import torch
    import torch.nn.functional as F
    from pipeline.models import MacroPolicyNet

    device = torch.device("cpu")
    model = MacroPolicyNet().to(device)
    ckpt = CKPT / "bc_policy.pt"
    if ckpt.exists():
        payload = torch.load(ckpt, map_location=device, weights_only=False)
        state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
        model.load_state_dict(state, strict=False)
        print(f"loaded BC warm start {ckpt}")
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)

    env = MacroKagEnv(opponent="starter", seed=seed)
    obs, _ = env.reset()
    ep_ret = 0.0
    for t in range(steps):
        board = torch.from_numpy(obs["board"]).unsqueeze(0)
        glob = torch.from_numpy(obs["global"]).unsqueeze(0)
        macro_logits, _, value = model(board, glob)
        dist = torch.distributions.Categorical(logits=macro_logits)
        action = dist.sample()
        logp = dist.log_prob(action)
        next_obs, reward, done, _, info = env.step(int(action.item()))
        # one-step actor-critic smoke
        adv = torch.tensor(reward, dtype=torch.float32) - value.detach()
        loss = -(logp * adv.detach()) + 0.5 * F.mse_loss(value, torch.tensor([reward], dtype=torch.float32))
        opt.zero_grad()
        loss.backward()
        opt.step()
        ep_ret += reward
        obs = next_obs
        if done:
            print(f"episode done at t={t} money={info.get('money')}")
            break
    out = CKPT / "ppo_smoke.pt"
    CKPT.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "meta": {"smoke_steps": steps, "return": ep_ret}}, out)
    print(f"smoke return={ep_ret:.2f} saved {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-steps", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ppo_smoke(steps=args.smoke_steps, seed=args.seed)


if __name__ == "__main__":
    main()
