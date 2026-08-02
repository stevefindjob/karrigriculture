"""Rate-limited Kaggriculture replay crawler with SQLite index."""
from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import time
from pathlib import Path

COMPETITION = "kaggriculture"
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
REPLAY_DIR = DATA / "replays"
INDEX_DB = DATA / "crawl_index.sqlite"


def connect() -> sqlite3.Connection:
    DATA.mkdir(parents=True, exist_ok=True)
    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(INDEX_DB)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS episodes (
            episode_id INTEGER PRIMARY KEY,
            source TEXT,
            rating REAL,
            status TEXT DEFAULT 'pending',
            path TEXT,
            error TEXT,
            updated_at REAL
        )
        """
    )
    conn.commit()
    return conn


def import_episode_ids(ids: list[int], source: str = "manual", rating: float | None = None) -> int:
    conn = connect()
    n = 0
    now = time.time()
    for eid in ids:
        cur = conn.execute("SELECT 1 FROM episodes WHERE episode_id=?", (eid,))
        if cur.fetchone():
            continue
        conn.execute(
            "INSERT INTO episodes(episode_id, source, rating, status, updated_at) VALUES (?,?,?,?,?)",
            (eid, source, rating, "pending", now),
        )
        n += 1
    conn.commit()
    conn.close()
    return n


def import_from_file(path: Path) -> int:
    text = path.read_text(encoding="utf-8").strip()
    ids: list[int] = []
    if path.suffix.lower() == ".json":
        data = json.loads(text)
        if isinstance(data, list):
            for item in data:
                if isinstance(item, int):
                    ids.append(item)
                elif isinstance(item, dict) and "episode_id" in item:
                    ids.append(int(item["episode_id"]))
                elif isinstance(item, dict) and "id" in item:
                    ids.append(int(item["id"]))
        elif isinstance(data, dict) and "episode_ids" in data:
            ids = [int(x) for x in data["episode_ids"]]
    else:
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            ids.append(int(line.split(",")[0].strip()))
    return import_episode_ids(ids, source=str(path.name))


def list_submission_episodes(submission_id: int) -> list[int]:
    """Use official CLI when available; return episode ids."""
    cmd = ["kaggle", "competitions", "episodes", str(submission_id), "-v"]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=120)
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as e:
        raise RuntimeError(f"kaggle episodes failed: {e}") from e
    ids: list[int] = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.replace("|", " ").split()
        for p in parts:
            if p.isdigit() and len(p) >= 5:
                ids.append(int(p))
                break
    return sorted(set(ids))


def download_replay(episode_id: int, min_interval: float = 2.0) -> Path:
    dest = REPLAY_DIR / f"{episode_id}.json"
    if dest.exists() and dest.stat().st_size > 100:
        return dest
    cmd = [
        "kaggle",
        "competitions",
        "replay",
        str(episode_id),
        "-p",
        str(REPLAY_DIR),
    ]
    time.sleep(min_interval)
    try:
        subprocess.check_call(cmd, timeout=180)
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as e:
        raise RuntimeError(str(e)) from e
    candidates = list(REPLAY_DIR.glob(f"*{episode_id}*.json"))
    if not candidates:
        raise RuntimeError(f"replay file missing for {episode_id}")
    src = max(candidates, key=lambda p: p.stat().st_mtime)
    if src != dest:
        src.replace(dest)
    return dest


def crawl(limit: int = 50, min_interval: float = 2.5, max_retries: int = 4) -> None:
    conn = connect()
    rows = conn.execute(
        "SELECT episode_id FROM episodes WHERE status IN ('pending','error') ORDER BY episode_id LIMIT ?",
        (limit,),
    ).fetchall()
    for (eid,) in rows:
        attempt = 0
        while attempt < max_retries:
            attempt += 1
            try:
                path = download_replay(eid, min_interval=min_interval * attempt)
                conn.execute(
                    "UPDATE episodes SET status=?, path=?, error=NULL, updated_at=? WHERE episode_id=?",
                    ("done", str(path), time.time(), eid),
                )
                conn.commit()
                print(f"OK {eid} -> {path}")
                break
            except Exception as e:  # noqa: BLE001
                conn.execute(
                    "UPDATE episodes SET status=?, error=?, updated_at=? WHERE episode_id=?",
                    ("error", str(e)[:500], time.time(), eid),
                )
                conn.commit()
                print(f"ERR {eid} attempt={attempt}: {e}")
                time.sleep(min_interval * (2 ** attempt))
    conn.close()


def status() -> None:
    conn = connect()
    rows = conn.execute("SELECT status, COUNT(*) FROM episodes GROUP BY status").fetchall()
    print("index:", INDEX_DB)
    for s, c in rows:
        print(f"  {s}: {c}")
    conn.close()


def main():
    ap = argparse.ArgumentParser(description="Kaggriculture replay crawler")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_imp = sub.add_parser("import-ids", help="Import episode ids from file")
    p_imp.add_argument("path", type=Path)

    p_add = sub.add_parser("add", help="Add episode ids on CLI")
    p_add.add_argument("ids", nargs="+", type=int)

    p_sub = sub.add_parser("from-submission", help="List+import episodes for a submission id")
    p_sub.add_argument("submission_id", type=int)

    p_crawl = sub.add_parser("crawl", help="Download pending replays")
    p_crawl.add_argument("--limit", type=int, default=50)
    p_crawl.add_argument("--interval", type=float, default=2.5)

    sub.add_parser("status")

    args = ap.parse_args()
    if args.cmd == "import-ids":
        n = import_from_file(args.path)
        print(f"imported {n} new ids")
    elif args.cmd == "add":
        n = import_episode_ids(args.ids)
        print(f"imported {n} new ids")
    elif args.cmd == "from-submission":
        ids = list_submission_episodes(args.submission_id)
        n = import_episode_ids(ids, source=f"submission:{args.submission_id}")
        print(f"found {len(ids)} episodes, imported {n} new")
    elif args.cmd == "crawl":
        crawl(limit=args.limit, min_interval=args.interval)
    elif args.cmd == "status":
        status()


if __name__ == "__main__":
    main()
