"""Rewrite every date field of the migrated data (SQLite rows and Qdrant payloads) to the one fixed stored format. Safe to repeat.

    python scripts/normalize_dates.py

Only the fields that were real dates in MongoDB (app/records.py DATE_FIELDS) are touched. Back up data/harbourline.db first.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ingest.store import close_db, normalize_dates

if __name__ == "__main__":
    try:
        print(normalize_dates())
    finally:
        close_db()
