"""Read completed DSPy runs recorded with the callback recipe in examples/dspy_capture.py."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

from ..rows import Closed, Event, Row, RowAdded
from ..schema import Schema
from .atif import STEP_COLUMNS, STEP_RECORD, TOOL_CALL_COLUMNS
from .base import Adapter
from .dspy_sanitize import sanitize

CAPTURE_FORMAT = "tracepress.dspy.v1"

RUN_COLUMNS = {
    "program": str,
    "model": str,
    "dspy_version": str,
    "task": dict,
    "task_id": str | int,
    "dataset": str,
    "question": str,
    "score": float,
    "prediction": object,
    "completions": list,
    "status": str,
    "error": dict,
    "started_at": str,
    "finished_at": str,
    "n_calls": int,
}
CALL_COLUMNS = {
    "depth": int,
    "instructions": str,
    "completions": list,
    "call_id": str,
    "parent_call_id": str,
    "kind": str,
    "name": str,
    "signature": str,
    "model": str,
    "started_at": str,
    "timestamp": str,
    "inputs": object,
    "outputs": object,
    "status": str,
    "error": dict,
}
CALL_RECORD = ("kind", "name", "signature", "model", "inputs", "outputs", "status", "error")


def _nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _load(path: Path) -> dict:
    try:
        capture = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path}: invalid DSPy capture JSON: {exc}") from exc
    if not isinstance(capture, dict) or capture.get("format") != CAPTURE_FORMAT:
        raise ValueError(f"{path}: expected a {CAPTURE_FORMAT} capture (see examples/dspy_capture.py)")

    run_id, calls = capture.get("run_id"), capture.get("calls")
    if not _nonempty_string(run_id) or not isinstance(calls, list) or not calls:
        raise ValueError(f"{path}: a DSPy capture needs a run_id and a non-empty calls list")
    if not isinstance(capture.get("task"), dict) or not _nonempty_string(capture.get("dspy_version")):
        raise ValueError(f"{path}: a DSPy capture needs task metadata and a dspy_version")
    score = capture.get("score")
    if score is not None and (
        isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score)
    ):
        raise ValueError(f"{path}: score must be a number or null")

    seen = set()
    for i, call in enumerate(calls, 1):
        if not isinstance(call, dict) or not _nonempty_string(call.get("id")):
            raise ValueError(f"{path}: call {i} must be an object with a non-empty id")
        ident, parent = call["id"], call.get("parent_id")
        if ident in seen:
            raise ValueError(f"{path}: duplicate call id {ident!r}")
        if i == 1:
            if ident != run_id or parent is not None:
                raise ValueError(f"{path}: the first call must be the root (id = run_id, no parent)")
        elif not isinstance(parent, str) or parent not in seen:
            raise ValueError(f"{path}: call {ident!r} must reference an earlier parent call, got {parent!r}")
        if not _nonempty_string(call.get("kind")) or not _nonempty_string(call.get("name")):
            raise ValueError(f"{path}: call {ident!r} needs a kind and a name")
        if call.get("status") not in ("ok", "error"):
            raise ValueError(f"{path}: call {ident!r} needs status 'ok' or 'error'")
        seen.add(ident)
    return sanitize(capture)


def _run_values(capture: dict) -> dict:
    task, root = capture["task"], capture["calls"][0]
    score = capture.get("score")
    return {
        "program": task.get("program", root["name"]),
        "model": capture.get("model"),
        "dspy_version": capture["dspy_version"],
        "task": task,
        "task_id": task.get("id"),
        "dataset": task.get("dataset"),
        "question": task.get("question", task.get("claim")),
        "score": float(score) if score is not None else None,
        "prediction": capture.get("prediction"),
        "completions": capture.get("completions"),
        "status": root["status"],
        "error": root.get("error"),
        "started_at": root.get("started_at"),
        "finished_at": root.get("finished_at"),
        "n_calls": len(capture["calls"]),
    }


def _text(value: Any) -> str | None:
    if value is None or isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _sandbox_plumbing(call: dict) -> bool:
    """DSPy 3.5 forwards sandbox operations through these reserved interpreter callbacks."""
    if call["kind"] != "interpreter":
        return False
    if call["name"] in ("startup", "shutdown"):
        return True
    inputs = call.get("inputs")
    if not isinstance(inputs, dict):
        return False
    if call["name"] == "tool_call":
        return inputs.get("tool_name") in (
            "__dspy_lm__",
            "__dspy_trace__",
            "__dspy_tool_call__",
            "__dspy_interpreter__",
        )
    variables = inputs.get("variables")
    return call["name"] == "execute" and isinstance(variables, dict) and "__dspy_spec" in variables


def _steps(capture: dict) -> Iterator[dict]:
    """Project a task and the actual actions, not every wrapper in the call tree."""
    calls = capture["calls"]
    children: dict[str, list[dict]] = {}
    for child in calls[1:]:
        children.setdefault(child["parent_id"], []).append(child)
    root = calls[0]
    question = _run_values(capture)["question"]
    if question is None:
        inputs = root.get("inputs")
        question = inputs
        if isinstance(inputs, dict) and "kwargs" in inputs and not inputs.get("args"):
            question = inputs["kwargs"]
    if question:
        yield _step(root, source="user", message=_text(question), timestamp=root.get("started_at"), error=None)

    covered = set()
    for call in calls:
        if call["id"] in covered:
            continue
        nested = children.get(call["id"], [])
        kind, name = call["kind"], call["name"]
        result, error = call.get("outputs"), call.get("error")
        if _sandbox_plumbing(call):
            if call["status"] == "error":
                yield _step(call, source="system", message=name, observation=_text(error))
            continue
        if kind in ("tool", "interpreter"):
            inputs = call.get("inputs") or {}
            args = inputs.get("kwargs", inputs) if isinstance(inputs, dict) else {"args": inputs}
            tool = {
                "id": call["id"],
                "name": name,
                "arguments": args,
                "result": _text(error if error is not None else result),
                "is_error": call["status"] == "error",
            }
            yield _step(call, tool_calls=[tool])
            continue

        # A predictor may issue several LM requests (fallback or n > 1).
        # One parsed decision is a step; retain every request in `calls`.
        predictor = call.get("is_predictor", name == "Predict")
        requests = [c for c in nested if c["kind"] == "lm"] if predictor else []
        if nested and not requests:
            if error and not any(c.get("error") == error for c in nested):
                yield _step(call, message=name, observation=_text(error))
            continue
        covered.update(c["id"] for c in requests)
        reasoning = None
        if isinstance(result, dict):
            fields = dict(result)
            reasoning = fields.pop("reasoning", None) or fields.pop("next_thought", None)
            # ReAct decisions carry proposed tools. Only observed executions count as tool_calls.
            if kind == "lm":
                fields = fields.get("message", fields)
            result = fields.get("answer") if isinstance(fields, dict) and list(fields) == ["answer"] else fields
        model = requests[-1].get("model") if requests else call.get("model")
        yield _step(call, message=_text(result), reasoning=_text(reasoning), observation=_text(error), model_name=model)


def _step(call: dict, **values) -> dict:
    return {
        **dict.fromkeys(STEP_COLUMNS),
        "source": "agent",
        "tool_calls": [],
        "is_sidechain": False,
        "call_id": call["id"],
        "timestamp": call.get("finished_at"),
        "error": call.get("error"),
        **values,
    }


class DSPyAdapter(Adapter):
    """All captured calls plus a step projection for agent analysis."""

    levels = ("run", "step")

    def __init__(self, paths: list[Path]):
        self.paths = paths

    def tables(self) -> dict[str, Schema]:
        return {
            "runs": Schema(("run",), dict(RUN_COLUMNS)),
            "calls": Schema(("run", "call"), dict(CALL_COLUMNS), record=CALL_RECORD),
            "steps": Schema(self.levels, {**STEP_COLUMNS, "call_id": str, "error": dict}, record=STEP_RECORD),
            "tool_calls": Schema(("run", "step", "call"), {**TOOL_CALL_COLUMNS, "call_id": str, "is_error": bool}),
        }

    async def events(self, table: str) -> AsyncIterator[Event]:
        seen = set()
        for path in self.paths:
            capture = await asyncio.to_thread(_load, path)
            run_id = capture["run_id"]
            if run_id in seen:
                raise ValueError(f"{path}: duplicate run id {run_id!r}")
            seen.add(run_id)
            key = (("run", run_id),)
            if table == "runs":
                yield RowAdded(Row(key, _run_values(capture)))
            elif table == "calls":
                depths = {None: -1}
                for i, call in enumerate(capture["calls"], 1):
                    parent = call.get("parent_id")
                    depths[call["id"]] = depths[parent] + 1
                    values = {name: call.get(name) for name in CALL_COLUMNS}
                    values.update(
                        call_id=call["id"],
                        parent_call_id=parent,
                        depth=depths[call["id"]],
                        timestamp=call.get("finished_at"),
                    )
                    yield RowAdded(Row((*key, ("call", i)), values))
            else:
                for i, step in enumerate(_steps(capture), 1):
                    step_key = (*key, ("step", i))
                    if table == "steps":
                        yield RowAdded(Row(step_key, step))
                    else:
                        for j, tool in enumerate(step["tool_calls"]):
                            yield RowAdded(
                                Row(
                                    (*step_key, ("call", j)),
                                    {
                                        "call_id": tool["id"],
                                        "timestamp": step["timestamp"],
                                        "name": tool["name"],
                                        "arguments": tool["arguments"],
                                        "result": tool["result"],
                                        "is_error": tool["is_error"],
                                    },
                                )
                            )
                        yield Closed(step_key)
            yield Closed(key)


def read_dspy(path: str | Path) -> DSPyAdapter:
    """Read a DSPy callback capture file or a directory of capture JSON files."""
    source = Path(path).expanduser()
    if source.is_dir():
        paths = sorted(p for p in source.glob("*.json") if p.is_file())
    else:
        paths = [source] if source.is_file() else []
    if not paths:
        raise FileNotFoundError(f"no DSPy capture files found at {path}")
    return DSPyAdapter(paths)
