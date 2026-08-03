# opponent_cadence.json schema

```json
{
  "synced_at": "ISO-8601",
  "source_episodes": ["89547372", "89547921"],
  "notes": "short free text",
  "open": {
    "cows": 3,
    "sheep": 1,
    "melon_seeds": 10,
    "wheat_seeds": 12
  },
  "targets": {
    "max_land": 3,
    "d8": {"L": 2, "C": 5, "S": 2, "B": 6, "cash_min": 800},
    "d10": {"L": 3, "C": 8, "S": 6, "B": 17, "cash_min": 1000},
    "d15": {"L": 3, "C": 8, "S": 6, "B": 40, "cash_min": 15000, "M": 8}
  },
  "sell_targets": {
    "WHEAT": 855,
    "STRAWBERRY": 309,
    "WOOL": 190,
    "MELON": 123
  },
  "cfg_overrides": {
    "max_land": 3,
    "land3_day": 99,
    "berry_d8": 10,
    "berry_d10": 22,
    "berry_d12": 38,
    "berry_late": 40,
    "max_sell_orders": 6,
    "melon_mid_cap": 10
  }
}
```

Merge: numeric sell/animal/berry targets use **max(old, new)** unless user overrides.
