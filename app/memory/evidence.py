"""Export a single owner's versioned memory evidence to a local pipe."""

import argparse
import json
import sqlite3
from pathlib import Path


def evidence(connection, owner):
    rows = connection.execute(
        "SELECT memory_id,kind,text,source,created_at,superseded_by,metadata FROM memories "
        "WHERE owner=? ORDER BY created_at,memory_id",
        (owner,),
    )
    for uid, kind, text, source, created, replacement, metadata in rows:
        info = json.loads(metadata)
        yield dict(
            id=uid,
            type=kind,
            text=text,
            source=source,
            created_at=created,
            superseded_by=replacement,
            topic=info.get("topic"),
            value=info.get("value"),
            user_id=owner,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--owner", required=True)
    args = parser.parse_args()
    db = sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        print(json.dumps(list(evidence(db, args.owner)), allow_nan=False))
    finally:
        db.close()


if __name__ == "__main__":
    main()
