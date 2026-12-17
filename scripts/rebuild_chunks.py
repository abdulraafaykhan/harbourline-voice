"""Give the Qdrant chunks collection its BM25 sparse vector next to the dense one, reusing the stored embeddings.

    python scripts/rebuild_chunks.py [--dry-run]

Stop the app first: the collection is briefly dropped and recreated. Nothing is re-embedded, so no embedding quota is used.
It copies chunks to chunks_rebuild and checks the copy, recreates chunks, copies back and checks again, then removes the copy.
Safe to repeat: when chunks is already complete it does nothing; when an earlier run stopped half way it carries on from the copy.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ingest.store import close_db, rebuild_chunks

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="say what would happen; change nothing")
    options = parser.parse_args()
    try:
        print(rebuild_chunks(dry_run=options.dry_run))
    finally:
        close_db()
