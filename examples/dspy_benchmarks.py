"""Capture DSPy programs on a small manifest of MATH, HotPotQA and HoVer examples.

Run: uv run python -m examples.dspy_benchmarks out/dspy-inputs/math.json --limit 1
Each case holds dataset/revision/config/split/id/question/answer. HotPotQA cases
also hold documents (title -> sentence list) and supporting_titles. RLM needs Deno.
"""

import argparse
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import dspy

from examples.dspy_capture import Capture


class Algebra(dspy.Signature):
    """Solve the algebra problem. If a Python interpreter is available, execute code to verify the result."""

    question: str = dspy.InputField()
    answer: str = dspy.OutputField(desc="Only the final value or expression, without boxing or explanation.")


class FactCheck(dspy.Signature):
    """Use Wikipedia search to verify this claim. Search for short names/entities, not the whole claim.
    Look for all the supporting pages. Return only SUPPORTED or NOT_SUPPORTED.
    """

    question: str = dspy.InputField()
    answer: str = dspy.OutputField()


class EvidenceQA(dspy.Signature):
    """Answer the question using the provided search tool. Return only a name, short phrase or yes/no."""

    question: str = dspy.InputField()
    answer: str = dspy.OutputField(desc="A short factoid or yes/no answer.")


def words(text):
    return set(re.findall(r"\w+", text.casefold()))


def make_search(documents):
    passages = [(title, " ".join(sentences)) for title, sentences in documents.items()]

    def search(query: str) -> list[dict[str, str]]:
        """Search the provided Wikipedia passages for evidence; return the two best matching pages."""
        terms = words(query) - {"a", "an", "are", "in", "is", "of", "the", "to", "was", "were", "what", "who"}
        ranked = sorted(passages, key=lambda p: 3 * len(words(p[0]) & terms) + len(words(p[1]) & terms), reverse=True)
        return [{"title": title, "text": text[:1800]} for title, text in ranked[:2]]

    return dspy.Tool(search)


class MultiHop(dspy.Module):
    def __init__(self, search, *, verify=False):
        self.search = search
        self.hops = 3 if verify else 2
        self.followup = dspy.ChainOfThought(
            dspy.make_signature(
                "question, passages: list[dict[str, str]] -> search_query",
                "Find the next missing fact. Return a short Wikipedia entity query, not a sentence.",
            )
        )
        instructions = (
            "Verify the claim. Answer only SUPPORTED or NOT_SUPPORTED."
            if verify
            else "Use the passages to answer with just a name, short phrase or yes/no, no explanation."
        )
        self.answer = dspy.ChainOfThought(
            dspy.make_signature("question, passages: list[dict[str, str]] -> answer", instructions)
        )

    def forward(self, question):
        passages = self.search(query=question)
        for _ in range(self.hops - 1):
            followup = self.followup(question=question, passages=passages).search_query
            passages = passages + self.search(query=followup)
        return self.answer(question=question, passages=passages)


def normalized_math(text):
    text = re.sub(r"\\(?:left|right|,|!)|[\s$]", "", text)
    text = re.sub(r"^\\boxed\{(.*)\}$", r"\1", text)
    text = re.sub(r"^[A-Za-z]\\in", "", text)
    return re.sub(r"\\(?:d|t)?frac\{(-?\d+)\}\{(\d+)\}", r"\1/\2", text)


def normalized_qa(text):
    text = re.sub(r"[^\w\s]", "", text.casefold())
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def wiki_search(query: str) -> list[dict[str, str]]:
    """Search 2017 Wikipedia abstracts. Prefer a short entity name."""
    from examples.dspy_wiki import search_wiki

    return search_wiki(WIKI, query)


WIKI = Path("out/dspy-inputs/wiki.db")
MODEL = "openai/gpt-4.1-mini"


def capture_case(lm, case, program_kind, output_dir, *, attempt=None):
    verify = case.get("benchmark") == "hover"
    if program_kind == "predict":
        program = dspy.Predict(Algebra)
    elif program_kind == "cot":
        program = dspy.ChainOfThought(Algebra)
    elif program_kind == "rlm":
        program = dspy.RLM(Algebra, max_iters=4, max_llm_calls=1)
    else:
        search = dspy.Tool(wiki_search) if verify else make_search(case["documents"])
        if program_kind == "react":
            program = dspy.ReAct(FactCheck if verify else EvidenceQA, [search], max_iters=4)
        else:
            program = MultiHop(search, verify=verify)

    capture = Capture()
    adapter = dspy.ChatAdapter(use_native_function_calling=program_kind == "react")
    prediction, score = None, None
    try:
        with dspy.context(lm=lm, adapter=adapter, callbacks=[capture]):
            prediction = program(question=case["question"])
    except Exception:
        if not capture.calls or next(iter(capture.calls.values())).get("status") != "error":
            raise
    else:
        normalize = normalized_qa if program_kind in ("react", "multihop") else normalized_math
        score = float(normalize(prediction.answer) == normalize(case["answer"]))

    task = {key: value for key, value in case.items() if key != "documents"}
    task.update(program=program_kind, attempt=attempt, score_metric="normalized_exact_match")
    if "supporting_titles" in case:
        found = {
            p["title"]
            for c in capture.calls.values()
            if c["kind"] == "tool" and c["name"] in ("search", "wiki_search")
            for p in (c["outputs"] or [])
        }
        supporting = set(case["supporting_titles"])
        task["supporting_page_recall"] = len(found & supporting) / len(supporting)
    task["cost_usd"] = sum(item.get("cost") or 0 for item in lm.history)
    run_id = next(iter(capture.calls))
    capture.write(
        output_dir / f"{program_kind}-{run_id}.json",
        model=lm.model,
        task=task,
        prediction=prediction,
        score=score,
    )
    return len(lm.history), task["cost_usd"]


def _key(task, program, attempt):
    return task["dataset"], task["revision"], task["id"], program, attempt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("out/dspy/runs"))
    parser.add_argument("--program", choices=("predict", "cot", "rlm", "react", "multihop"), action="append")
    parser.add_argument("--limit", type=int, help="Use the first N questions")
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))[: args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    for path in args.output_dir.glob("*.json"):
        capture = json.loads(path.read_text(encoding="utf-8"))
        if capture.get("model") == MODEL:
            task = capture["task"]
            done.add(_key(task, task["program"], task["attempt"]))

    jobs = []
    for case in cases:
        programs = ("predict", "cot", "rlm") if case["benchmark"] == "math" else ("react", "multihop")
        for program in programs:
            if args.program and program not in args.program:
                continue
            for attempt in range(1, args.attempts + 1):
                if _key(case, program, attempt) not in done:
                    jobs.append((case, program, attempt))
    if any(p == "rlm" for _, p, _ in jobs) and not shutil.which("deno"):
        parser.error("RLM requires Deno for the DSPy sandbox")
    if any(c["benchmark"] == "hover" for c, _, _ in jobs) and not WIKI.is_file():
        parser.error("HoVer requires the local Wikipedia index; see examples/dspy_wiki.py")

    def run(job):
        case, program, attempt = job
        lm = dspy.LM(
            MODEL, api_base="https://api.openai.com/v1", max_tokens=650, temperature=0.7, cache=False, num_retries=0
        )
        return capture_case(lm, case, program, args.output_dir, attempt=attempt)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        stats = list(pool.map(run, jobs))
    print(
        f"New runs: {len(jobs)}; LM responses: {sum(n for n, _ in stats)}; reported cost: ${sum(c for _, c in stats):.6f}"
    )


if __name__ == "__main__":
    main()
