"""Append-only trade journal (JSONL) for attribution and post-hoc review."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from logger import setup_logger

logger = setup_logger(__name__)


def _default_path() -> str:
    base = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(base, exist_ok=True)
    return os.path.join(base, "trade_journal.jsonl")


def append_entry(entry: Dict[str, Any], path: Optional[str] = None) -> Dict[str, Any]:
    path = path or _default_path()
    rec = dict(entry)
    rec["id"] = str(uuid.uuid4())
    rec["ts"] = datetime.now(timezone.utc).isoformat()
    line = json.dumps(rec, default=str) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)
    logger.info(f"Journal entry {rec['id']} for {rec.get('ticker')}")
    return rec


def read_entries(
    limit: int = 50,
    ticker: Optional[str] = None,
    path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    path = path or _default_path()
    if not os.path.exists(path):
        return []
    rows: List[Dict[str, Any]] = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError as e:
        logger.warning(f"Journal read failed: {e}")
        return []
    if ticker:
        tu = ticker.upper()
        rows = [r for r in rows if str(r.get("ticker", "")).upper() == tu]
    rows.reverse()
    return rows[:limit]


def update_entry_outcome(
    entry_id: str,
    outcome_note: str,
    realized_pnl_usd: Optional[float] = None,
    path: Optional[str] = None,
) -> bool:
    """Rewrite file replacing matching id (simple approach for small files)."""
    path = path or _default_path()
    if not os.path.exists(path):
        return False
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    changed = False
    new_lines = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            new_lines.append(line + "\n")
            continue
        if obj.get("id") == entry_id:
            obj["outcome_note"] = outcome_note
            if realized_pnl_usd is not None:
                obj["realized_pnl_usd"] = realized_pnl_usd
            obj["outcome_ts"] = datetime.now(timezone.utc).isoformat()
            changed = True
            new_lines.append(json.dumps(obj, default=str) + "\n")
        else:
            new_lines.append(line + "\n")
    if not changed:
        return False
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(new_lines)
    return True
