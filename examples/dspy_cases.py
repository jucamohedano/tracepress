"""Generate three 10-case manifests from pinned Hugging Face dataset revisions.

From the repo root:
    uv run --locked --no-sync --with pyarrow==23.0.1 python -m examples.dspy_cases
"""

import json
from io import BytesIO
from itertools import islice
from pathlib import Path

import pyarrow.parquet as pq
import requests

SOURCES = {
    "math": (
        "SevenAIGmbH/MATH-lighteval",
        "0530c78699ea5e8eb5530600900e1f328b48acad",
        "algebra",
        "test",
        "algebra/test-00000-of-00001.parquet",
    ),
    "hotpotqa": (
        "hotpotqa/hotpot_qa",
        "1908d6afbbead072334abe2965f91bd2709910ab",
        "distractor",
        "validation",
        "distractor/validation-00000-of-00001.parquet",
    ),
    "hover": (
        "vincentkoc/hover-parquet",
        "e9a213e4f229f5f810c330957ac7754a7109023a",
        "default",
        "train",
        "data/train.parquet",
    ),
}
COUNT = 10
OUTPUT = Path("out/dspy-inputs")


def parquet_rows(dataset, revision, file):
    response = requests.get(f"{dataset}/resolve/{revision}/{file}", timeout=60)
    response.raise_for_status()
    source = response.history[0] if response.history else response
    resolved = source.headers.get("X-Repo-Commit")
    if resolved != revision:
        raise ValueError(f"{dataset}: expected revision {revision}, got {resolved}")
    for batch in pq.ParquetFile(BytesIO(response.content)).iter_batches(batch_size=256):
        yield from batch.to_pylist()


def boxed_answer(solution):
    _, sep, tail = solution.rpartition(r"\boxed{")
    if sep:
        depth = 1
        for i, char in enumerate(tail):
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return tail[:i]
    raise ValueError("MATH solution has no complete boxed answer")


def unique_three_hop(rows):
    seen = set()
    for row in rows:
        if row["num_hops"] == 3 and row["hpqa_id"] not in seen:
            seen.add(row["hpqa_id"])
            yield row


def cases(benchmark):
    repo, revision, config, split, file = SOURCES[benchmark]
    dataset = f"https://huggingface.co/datasets/{repo}"
    rows = parquet_rows(dataset, revision, file)
    # Match the DSPy multihop tutorial's filter and deduplication, without shuffling.
    if benchmark == "hover":
        rows = unique_three_hop(rows)
    meta = {"benchmark": benchmark, "dataset": dataset, "revision": revision, "config": config, "split": split}
    for index, row in enumerate(islice(rows, COUNT)):
        if benchmark == "math":
            yield dict(meta, id=str(index), question=row["problem"], answer=boxed_answer(row["solution"]))
        elif benchmark == "hotpotqa":
            context = row["context"]
            yield dict(
                meta,
                id=row["id"],
                question=row["question"],
                answer=row["answer"],
                documents=dict(zip(context["title"], context["sentences"], strict=True)),
                supporting_titles=list(dict.fromkeys(row["supporting_facts"]["title"])),
            )
        else:
            yield dict(
                meta,
                id=str(row["id"]),
                question=row["claim"],
                answer=("NOT_SUPPORTED", "SUPPORTED")[row["label"]],
                supporting_titles=list(dict.fromkeys(fact["key"] for fact in row["supporting_facts"])),
            )


def main():
    manifests = {name: list(cases(name)) for name in SOURCES}
    for name, manifest in manifests.items():
        if len(manifest) != COUNT:
            raise ValueError(f"{name}: expected {COUNT} cases, found {len(manifest)}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, manifest in manifests.items():
        path = OUTPUT / f"{name}.json"
        path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{path}: {len(manifest)} cases")


if __name__ == "__main__":
    main()
