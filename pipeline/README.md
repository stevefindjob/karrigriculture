# Kaggriculture training pipeline

## Quick start

```bash
# use project venv
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt

# 1) import episode ids then crawl (rate-limited)
.\.venv\Scripts\python.exe -m pipeline.crawl.crawler add 12345678
.\.venv\Scripts\python.exe -m pipeline.crawl.crawler import-ids data/episode_ids.txt
.\.venv\Scripts\python.exe -m pipeline.crawl.crawler crawl --limit 20 --interval 2.5
.\.venv\Scripts\python.exe -m pipeline.crawl.crawler status

# 2) parse replays -> BC dataset
.\.venv\Scripts\python.exe -m pipeline.parse --stride 2

# 3) behavior cloning (creates synthetic data if no replays yet)
.\.venv\Scripts\python.exe pipeline/train_bc.py --epochs 3

# 4) eval hybrid vs starter
.\.venv\Scripts\python.exe eval_gate.py --agent agents/hybrid_agent.py --opponent starter --seeds 0 1

# 5) PPO smoke (macro self-play scaffold)
.\.venv\Scripts\python.exe pipeline/train_ppo.py --smoke-steps 32
```

Hybrid agent uses optional `data/checkpoints/bc_policy.pt` for macro intents,
`pipeline/quant` for sells, and `agents/micro_executor` for pathing/farm ops.
