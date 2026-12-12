"""Build the local Wikipedia abstract search index for DSPy HoVer.

    archive=$(hf download --quiet dspy/cache wiki.abstracts.2017.tar.gz \
        --revision ef6a5e72a98b47cef31574a400fea8fe149559a3)
    uv run --locked --no-sync python -m examples.dspy_wiki "$archive" out/dspy-inputs/wiki.db
"""

import argparse
import json
import re
import sqlite3
import tarfile
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

_STOP_WORDS = frozenset(
    "a an and are as at be been being both by did do does for from had has have how in is it its "  # noqa: SIM905
    "of on or s than that the their there these they this to was were what when where which who "
    "with would".split()
)


def _abstracts(archive: Path):
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if member.isfile() and Path(member.name).name == "wiki.abstracts.2017.jsonl":
                with tar.extractfile(member) as jsonl:
                    for line in jsonl:
                        row = json.loads(line)
                        yield row["title"], " ".join(row["text"])
                return
    raise ValueError(f"Wikipedia abstracts JSONL not found in {archive}")


def build_wiki(archive: Path, path: Path) -> int:
    """Stream the corpus into FTS5 and publish the index only once complete."""
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        db_path = Path(temp) / "wiki.db"
        with closing(sqlite3.connect(db_path)) as db, db:
            db.execute("PRAGMA journal_mode = OFF")
            db.execute("PRAGMA synchronous = OFF")
            db.execute("CREATE VIRTUAL TABLE wiki USING fts5(title, text, tokenize='porter unicode61')")
            count = db.executemany("INSERT INTO wiki(title, text) VALUES (?, ?)", _abstracts(archive)).rowcount
            db.execute("INSERT INTO wiki(wiki) VALUES ('optimize')")
        path.hardlink_to(db_path)
    return count


def search_wiki(path: Path, query: str) -> list[dict[str, str]]:
    """Return up to four Wikipedia abstracts matching a natural-language query."""
    words = re.findall(r"[^\W_]+", query.lower())
    terms = [word for word in dict.fromkeys(words) if word not in _STOP_WORDS] or words
    if not terms:
        return []
    quoted = [f'"{word}"' for word in terms[:16]]
    title_match = "title: (" + " OR ".join(quoted) + ")"
    # Broad OR over article bodies makes full-claim searches slow. Use title
    # matches for claims, and body matches only for short conjunctive queries.
    matches = (" AND ".join(quoted), title_match) if 2 <= len(terms) <= 4 else (title_match,)
    results = {}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for match in matches:
            rows = db.execute(
                "SELECT title, text FROM wiki WHERE wiki MATCH ? ORDER BY bm25(wiki, 8.0, 1.0), rowid LIMIT 4",
                (match,),
            )
            for title, text in rows:
                results.setdefault(title, {"title": title, "text": text})
                if len(results) == 4:
                    return list(results.values())
    return list(results.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("archive", type=Path)
    parser.add_argument("index", type=Path)
    args = parser.parse_args()
    count = build_wiki(args.archive, args.index)
    print(f"Indexed {count:,} abstracts in {args.index}")


if __name__ == "__main__":
    main()
