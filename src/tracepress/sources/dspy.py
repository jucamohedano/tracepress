"""Native DSPy 3.5 histories, with step projections for RLM and ReAct."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass
from pathlib import Path

from dspy.adapters.types.base_type import CUSTOM_TYPE_START_IDENTIFIER
from dspy.primitives.repl_types import REPLEntry, is_repl_event, split_repl_event

from ..rows import Closed, Event, Row, RowAdded
from ..schema import Schema
from .base import IMAGE_PLACEHOLDER, STEP_COLUMNS, TOOL_CALL_COLUMNS, Source, emit_step_events, find_files

_INLINE_MEDIA = re.compile(r"data:[\w.+/-]+;base64,[A-Za-z0-9+/=]+", re.IGNORECASE)


def _clean_content(value):
    """Keep structured DSPy fields intact, including lists of typed values."""
    if isinstance(value, dict):
        return {key: _clean_content(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean_content(item) for item in value]
    if isinstance(value, str):
        if CUSTOM_TYPE_START_IDENTIFIER + '[{"type": "image"' in value:
            return IMAGE_PLACEHOLDER
        return _INLINE_MEDIA.sub("[media omitted]", value)
    return value


def _rlm_step(message: dict) -> dict:
    # DSPy uses field order around repl_entry to distinguish signature inputs from outputs.
    inputs, entry, outputs = split_repl_event(message)
    if "iteration" in outputs or "variables_info" in outputs:
        raise ValueError("preserve DSPy's key order: metadata must precede repl_entry")
    iteration = inputs.pop("iteration", None)
    variables = inputs.pop("variables_info", None)
    if iteration is not None and not isinstance(iteration, str):
        raise ValueError("invalid iteration label")
    if variables is not None and not isinstance(variables, list):
        raise ValueError("invalid variable descriptions")
    executed = isinstance(entry, REPLEntry)
    return {
        "kind": "entry" if executed else "extract_fallback",
        "iteration": iteration,
        "variables_info": variables,
        "inputs": inputs,
        "outputs": outputs,
        "code": entry.code if executed else None,
        "message": entry.code if executed else json.dumps(outputs, ensure_ascii=False),
        "reasoning": entry.reasoning if executed else None,
        "observation": entry.output if executed else None,
    }


def _tool_calls(group: dict) -> list[dict]:
    """Keep every request, matching recorded results by ID within this turn only."""
    requests = group["tool_calls"]
    wrapper = group.get("tool_call_results")
    results = [] if wrapper is None else wrapper["tool_call_results"]
    if not isinstance(requests, list) or not requests or not isinstance(results, list):
        raise ValueError("expected tool requests and optional results")
    by_id = {}
    for result in results:
        ident = result["call_id"]
        if not isinstance(ident, str) or not ident or ident in by_id:
            raise ValueError("missing or duplicate tool result ID")
        if not isinstance(result["is_error"], bool):
            raise TypeError("invalid tool error flag")
        by_id[ident] = result

    calls = []
    seen = set()
    for request in requests:
        ident, name, args = request.get("id"), request["name"], request["args"]
        if not isinstance(name, str) or not name or not isinstance(args, dict):
            raise ValueError("invalid tool request")
        if ident is not None:
            if not isinstance(ident, str) or not ident or ident in seen:
                raise ValueError("invalid or duplicate tool request ID")
            seen.add(ident)
        result = by_id.pop(ident, None)
        call = {"id": ident, "name": name, "arguments": args, "result": None, "is_error": None}
        if result is not None:
            if result["name"] != name:
                raise ValueError("tool result name does not match request")
            call.update(result=result["value"], is_error=result["is_error"])
        calls.append(call)
    if by_id:
        raise ValueError("unexpected tool result")
    return calls


def _tool_step(message: dict) -> dict:
    calls = _tool_calls(message["tool_calls"])
    # ReAct appends the successful submit return value to the event as output fields.
    outputs = {}
    for call in calls:
        if call["name"] == "submit" and call["is_error"] is False:
            outputs = call["result"]
            if not isinstance(outputs, dict) or any(k not in message or message[k] != v for k, v in outputs.items()):
                raise ValueError("inconsistent ReAct submission")
    reserved = {"turn_budget", "next_thought", "tool_calls", *outputs}
    return {
        "kind": "react" if "turn_budget" in message or "next_thought" in message or outputs else "tools",
        "inputs": {k: v for k, v in message.items() if k not in reserved},
        "outputs": outputs,
        "turn_budget": message.get("turn_budget"),
        "reasoning": message.get("next_thought"),
        "tool_calls": calls,
        "message": json.dumps(outputs, ensure_ascii=False) if outputs else None,
    }


def _step(message: dict) -> dict:
    # RLM inputs can themselves be named tool_calls, so prefer the tagged entry.
    if "tool_calls" in message and not is_repl_event(message):
        fields = _tool_step(message)
    else:
        fields = _rlm_step(message)
    return {
        **dict.fromkeys(STEP_COLUMNS),
        "source": "agent",
        "is_sidechain": False,
        "tool_calls": [],
        "iteration": None,
        "variables_info": None,
        "code": None,
        "turn_budget": None,
        **fields,
    }


@dataclass
class _History:
    program: str
    messages: list[dict]
    steps: list[dict]


def _load_history(path: Path, *, allow_generic: bool = False) -> _History:
    try:
        text = path.read_text(encoding="utf-8")
        history = _clean_content(json.loads(text))
    except ValueError as exc:
        raise ValueError(f"{path}: invalid DSPy history JSON: {exc}") from exc
    messages = history.get("messages") if isinstance(history, dict) else None
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{path}: expected a DSPy history with a non-empty messages list")
    steps = []
    program = ""
    for i, message in enumerate(messages, 1):
        try:
            if not isinstance(message, dict):
                raise TypeError("expected a message object")
            # Never reinterpret a malformed agent event as an ordinary message.
            if message.keys() & {"repl_entry", "tool_calls", "next_thought", "turn_budget"}:
                step = _step(message)
                kind = "tools" if step["kind"] in ("tools", "react") else "rlm"
                steps.append(step)
            elif allow_generic:
                kind = "generic"
            else:
                raise ValueError("unrecognized history; pass allow_generic=True for custom messages")
            if program and program != kind:
                raise ValueError("mixed message formats within one history")
            program = kind
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}: invalid DSPy history event at message {i}") from exc
    # A ReAct turn can lack a thought or budget. Classify the history as a whole.
    if program == "tools" and any(step["kind"] == "react" for step in steps):
        program = "react"
        for step in steps:
            step["kind"] = program
    return _History(program, messages, steps)


class DSPySource(Source):
    """One history per file. Continued conversations can restart the iteration counter."""

    levels = ("history", "step")

    def __init__(self, paths: list[Path], *, allow_generic: bool = False):
        self.paths = paths
        self.allow_generic = allow_generic
        self._parsed: dict[Path, _History] = {}
        self._inflight: dict[tuple[asyncio.AbstractEventLoop, Path], asyncio.Task[_History]] = {}

    async def _load(self, path: Path) -> _History:
        """Share a parse when tables consume the same file concurrently."""
        if path in self._parsed:
            return self._parsed[path]
        key = (asyncio.get_running_loop(), path)
        task = self._inflight.get(key)
        if task is None:
            task = asyncio.create_task(asyncio.to_thread(_load_history, path, allow_generic=self.allow_generic))
            self._inflight[key] = task
        try:
            history = await asyncio.shield(task)
        finally:
            self._inflight.pop(key, None)
        self._parsed[path] = history
        return history

    def tables(self) -> dict[str, Schema]:
        return {
            "histories": Schema(
                ("history",), {"program": str, "n_messages": int, "n_steps": int, "n_executions": int, "outputs": dict}
            ),
            "messages": Schema(("history", "message"), {"payload": dict}),
            "steps": Schema(
                self.levels,
                {
                    **STEP_COLUMNS,
                    "kind": str,
                    "iteration": str,
                    "turn_budget": str,
                    "variables_info": list,
                    "inputs": dict,
                    "outputs": dict,
                    "code": str,
                },
            ),
            "tool_calls": Schema(
                (*self.levels, "call"), {**TOOL_CALL_COLUMNS, "call_id": str, "result": object, "is_error": bool}
            ),
        }

    async def events(self, table: str) -> AsyncIterator[Event]:
        for path in self.paths:
            key = (("history", str(path)),)
            history = await self._load(path)
            steps = history.steps
            if table == "histories":
                yield RowAdded(
                    Row(
                        key,
                        {
                            "program": history.program,
                            "n_messages": len(history.messages),
                            "n_steps": len(steps),
                            "n_executions": sum(s["kind"] == "entry" for s in steps),
                            "outputs": steps[-1]["outputs"] if steps else {},
                        },
                    )
                )
            elif table == "messages":
                for i, fields in enumerate(history.messages, 1):
                    yield RowAdded(Row((*key, ("message", i)), {"payload": fields}))
            else:
                for event in emit_step_events(
                    key, steps, table, call_extra=lambda _, call: {"call_id": call["id"], "is_error": call["is_error"]}
                ):
                    yield event
            yield Closed(key)


def read_dspy(path: str | Path | Iterable[str | Path], *, allow_generic: bool = False) -> DSPySource:
    """Read DSPy history JSON from a file, directory (recursive), glob or list of files.

    Set allow_generic=True to also expose custom histories as messages without inferring steps.
    """
    paths = sorted(set(find_files(path, "*.json")))
    for file in paths:
        if not file.is_file():
            raise FileNotFoundError(f"not a DSPy history file: {file}")
    if not paths:
        raise FileNotFoundError(f"no DSPy history files found at {path}")
    return DSPySource(paths, allow_generic=allow_generic)
