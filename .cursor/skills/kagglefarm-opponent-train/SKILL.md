---
name: kagglefarm-opponent-train
description: >-
  Trains and syncs the local Kaggriculture meta opponent (opponent_meta) whenever
  the user provides replays for distillation, improves agent_v5, or starts a
  Kaggriculture chat. Use when the user mentions replay, distill, opponent,
  starter, eval_gate, senkin, meta, kagglefarm, agent_v5, or Kaggriculture
  local training. Also use at the start of every chat in the c:\kg / Kaggriculture
  workspace to sync opponent strength with the latest replay cadence and agent.
---

# kagglefarm_opponent train

Keep a **strong local opponent** in lockstep with replay distillation and agent work.
Do **not** only tune vs builtin `starter`.

## Artifacts (repo root `c:\kg`)

| Path | Role |
|------|------|
| `agents/opponent_meta.py` | Local strong opponent (`agent(obs)` entry) |
| `data/opponent_cadence.json` | Cadence distilled from top replays + last sync stamp |
| `data/_meta_probe.py` | Sell/structure dashboard vs starter + senkin refs |
| `eval_gate.py` | `--opponent agents/opponent_meta.py` or `--opponent self` |

## When to run (mandatory)

Run the **Sync checklist** below when **any** of these happen:

1. **New chat** in this workspace (Kaggriculture / `c:\kg`)
2. User attaches / points to a **replay** (JSON / episode id) for distill or analysis
3. User changes **`agent_v5.py`** or asks to improve score / wall / sheep / wheat
4. User says distill / opponent / meta / senkin / 本地对手

If nothing changed since `data/opponent_cadence.json` → `synced_at` and agent mtime, say so in one line and skip heavy work.

## Sync checklist

Copy and track:

```
Opponent sync:
- [ ] 1. Read data/opponent_cadence.json (or create from template)
- [ ] 2. If new replay(s): extract cadence → merge into JSON (never weaken targets blindly)
- [ ] 3. Update agents/opponent_meta.py CFG / buy order to match cadence
- [ ] 4. Smoke: eval_gate agent_v5 vs opponent_meta, seeds 0 1 2 (or 0-4 if budget)
- [ ] 5. Bump synced_at + source_episodes; brief user: what got stronger
```

### 1–2. Extract cadence from replay

From each replay (winner farm, or both if mutual meta):

- Checkpoints at days **5, 8, 10, 12, 15, 20**: `L, C, S, B, M, cash`
- Lifetime sells: `WHEAT, STRAWBERRY, WOOL, MELON, MILK, FERTILIZER`
- Open: day0 animals / melon / wheat intent
- Land stops at **3** unless evidence of productive 4th

Merge rule: take **max** of sheep/berry/wheat-sell targets across new + old cadence (opponent should get harder, not softer). Soften only if user explicitly says the prior target was wrong.

Write fields into `data/opponent_cadence.json` (see schema in [cadence-schema.md](cadence-schema.md)).

Prefer existing helpers if present: `data/_analyze_gap.py`, `data/_senkin_h1.py`, `analyze_replay.py`. Else one-off Python via kaggle_environments / replay JSON is fine.

### 3. Upgrade `agents/opponent_meta.py`

- Opponent is a **rule clone aimed at meta**, not a copy of submission-safe `agent_v5` knobs.
- Prefer meta shape even if it loses vs starter: `max_land=3`, sheep→6 by ~d10, wheat buy/sell trade, melon park past d15, berry wall ~35–40 then monetize.
- Keep a working `agent(obs)` API identical to `agent_v5`.
- If `agent_v5` gained a robust micro fix (pathing, DROP, feed), port the fix into opponent too so the opponent stays mechanically competent.
- Do **not** replace opponent with BC-only / incomplete hybrid unless it beats current opponent in a recorded matchup.

### 4. Eval commands

```powershell
# Dual track
.\.venv\Scripts\python.exe eval_gate.py --agent agent_v5.py --opponent starter --seeds 0 1 2 3 4
.\.venv\Scripts\python.exe eval_gate.py --agent agent_v5.py --opponent agents/opponent_meta.py --seeds 0 1 2 3 4

# Structure / sells
.\.venv\Scripts\python.exe data/_meta_probe.py
```

Gate vs starter still matters for submit (`mean≥90k`, `≥4/5 d15 B≥35`). Opponent track is for **regression toward meta**, not a substitute gate.

### 5. User report (short)

- Cadence sources (episode ids)
- Opponent deltas (e.g. want_sheep d10 2→6, max_land 4→3, Wsell target ↑)
- Matchup: v5 vs opponent scores (and vs starter if run)

## Distill + opponent (same turn)

When user asks to distill from replays into `agent_v5` / hybrid:

1. Update **agent** as requested
2. **Same turn**, update opponent from the **same** replays (this skill)
3. Never distill agent only and leave opponent on stale starter-level behavior

## Anti-patterns

- Tuning only vs `starter` then claiming meta progress
- Forcing `max_land=3` onto submit agent when it fails local gate — keep that pressure on **opponent**, not necessarily on submit CFG
- Full neural opponent without a working micro executor
- Editing the plan file the user attached unless asked

## Optional script

If present, run:

```powershell
.\.venv\Scripts\python.exe pipeline/sync_opponent_from_replay.py --replay path\to\ep.json
```

Otherwise perform extract/merge/edit manually per this skill.
