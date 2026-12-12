"""Capture two small DSPy runs and read them with ``tp.read.dspy``.

Run: uv run python examples/dspy_capture.py  # uses OPENAI_API_KEY
The demos use synthetic data and write new capture files under out/dspy/demo/.
Captures omit inline media and common credentials. They still contain sensitive
program inputs, model prompts, outputs, tool results and error messages.
"""

import argparse
import json
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from datetime import date, datetime, time, timezone
from math import isfinite
from pathlib import Path
from threading import Lock

import dspy
from dspy.lm15 import AudioPart, BinaryPart, BuiltinTool, DocumentPart, ImagePart, Request, Response, VideoPart
from dspy.teleprompt.bootstrap_trace import bootstrap_trace_data
from dspy.utils.callback import ACTIVE_CALL_ID, BaseCallback
from pydantic import BaseModel, RootModel

from tracepress.adapters.dspy import CAPTURE_FORMAT
from tracepress.adapters.dspy_sanitize import sanitize

_GENERATION_OPTIONS = (
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "stop",
    "seed",
    "frequency_penalty",
    "presence_penalty",
    "reasoning",
    "reasoning_effort",
    "n",
    "num_generations",
)
_MEDIA_TYPES = (
    bytes,
    bytearray,
    memoryview,
    dspy.Image,
    dspy.Audio,
    dspy.File,
    ImagePart,
    AudioPart,
    VideoPart,
    DocumentPart,
    BinaryPart,
)


def generation_options(config):
    get = config.get if isinstance(config, Mapping) else lambda key: getattr(config, key, None)
    return {key: value for key in _GENERATION_OPTIONS if (value := get(key)) is not None}


def json_value(value, ancestors=frozenset()):
    """Snapshot typed values without formatting custom DSPy types or arbitrary objects."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if isfinite(value) else None
    if isinstance(value, _MEDIA_TYPES):
        return "[media omitted]"
    if isinstance(value, (date, time)):
        return value.isoformat()
    fallback = {"type": type(value).__name__}
    if id(value) in ancestors:
        return fallback
    descendants = ancestors | {id(value)}
    try:
        if isinstance(value, dspy.FinalOutput):
            return {"final": json_value(value.output, descendants)}
        if isinstance(value, Request):
            value = {
                "model": value.model,
                "messages": value.messages,
                "system": value.system,
                "tools": value.tools,
                "config": generation_options(value.config),
            }
        elif isinstance(value, Response):
            value = {"message": value.message, "usage": value.usage, "finish_reason": value.finish_reason}
        elif isinstance(value, BuiltinTool):
            value = {"name": value.name, "type": value.type}
        elif isinstance(value, dspy.Tool):
            value = {"name": value.name, "description": value.desc, "arguments": value.args}
        elif isinstance(value, dspy.Example):
            value = dict(value.items())
        elif isinstance(value, RootModel):
            return json_value(value.root, descendants)
        elif isinstance(value, BaseModel):
            value = dict(value)
        elif is_dataclass(value) and not isinstance(value, type):
            value = {field.name: getattr(value, field.name) for field in fields(value) if field.name != "continuation"}
        if isinstance(value, Mapping):
            return {
                str(key): json_value(item, descendants)
                for key, item in value.items()
                if isinstance(key, (str, int, float, bool))
            }
        if isinstance(value, (list, tuple, set, frozenset)):
            return [json_value(item, descendants) for item in value]
    except Exception:  # noqa: BLE001 - custom model and mapping access can fail.
        return fallback
    return fallback


def completions_of(prediction):
    if (
        isinstance(prediction, dspy.Prediction)
        and (completions := prediction.completions) is not None
        and any(completions.items())
        and len(completions) > 1
    ):
        return {"completions": [json_value(completions[index]) for index in range(len(completions))]}
    return {}


def execution_error(exception):
    if exception is None:
        return None
    try:
        message = str(exception)
    except Exception:  # noqa: BLE001 - an arbitrary exception can have a broken __str__.
        message = None
    return {"type": type(exception).__name__, "message": message}


def now():
    return datetime.now(timezone.utc).isoformat()


class Capture(BaseCallback):
    """Record one completed program invocation, including concurrent child calls."""

    def __init__(self):
        self.calls = {}
        self._lock = Lock()
        self._secrets = set()

    def start(self, kind, call_id, instance, inputs, *, name=None, signature=None):
        started_at = now()
        parent = ACTIVE_CALL_ID.get()
        name = name or getattr(instance, "name", None)
        model = getattr(instance, "model", None)
        call = {
            "id": call_id,
            "parent_id": parent,
            "kind": kind,
            "name": name if isinstance(name, str) and name.strip() else type(instance).__name__,
            "signature": signature if isinstance(signature, str) else None,
            "model": model if isinstance(model, str) else None,
            "started_at": started_at,
            "inputs": json_value(inputs),
        }
        if isinstance(instance, dspy.Predict):
            call["is_predictor"] = True
        if isinstance(signature, type) and issubclass(signature, dspy.Signature):
            call.update(signature=signature.signature, instructions=signature.instructions)
        with self._lock:
            # A caller such as Evaluate can be outside the recorded program boundary.
            if not self.calls:
                call["parent_id"] = None
            self.calls[call_id] = call

    def end(self, call_id, outputs, exception=None):
        result = {
            "finished_at": now(),
            "status": "error" if exception is not None else "ok",
            "error": execution_error(exception),
            "outputs": json_value(outputs),
            **completions_of(outputs),
        }
        with self._lock:
            if call_id in self.calls:
                self.calls[call_id].update(result)

    def _note_credentials(self, *options):
        values = set()
        for config in options:
            if not isinstance(config, Mapping):
                continue
            for key in ("api_key", "api_base", "base_url"):
                value = config.get(key)
                if isinstance(value, str) and value:
                    values.add(value)
            for key in ("headers", "extra_headers"):
                headers = config.get(key)
                if isinstance(headers, Mapping):
                    for field, value in headers.items():
                        if not any(k in field.lower() for k in ("auth", "key", "token", "cookie", "secret")):
                            continue
                        if isinstance(value, str) and value:
                            values.add(value)
                            if value.casefold().startswith(("bearer ", "basic ")):
                                values.add(value.split(maxsplit=1)[-1])
        with self._lock:
            self._secrets.update(values)

    def on_module_start(self, call_id, instance, inputs):
        kwargs = inputs.get("kwargs", {})
        signature = kwargs.get("signature", getattr(instance, "signature", None))
        if isinstance(instance, dspy.Predict) and "config" in kwargs:
            config = kwargs["config"]
            self._note_credentials(config)
            inputs = {**inputs, "kwargs": {**kwargs, "config": generation_options(config)}}
        self.start("module", call_id, instance, inputs, signature=signature)

    def on_tool_start(self, call_id, instance, inputs):
        self.start("tool", call_id, instance, inputs)

    def on_lm_start(self, call_id, instance, inputs):
        options = inputs.get("options", {})
        defaults = instance.kwargs
        self._note_credentials(defaults, options)
        prompt = inputs.get("prompt")
        if prompt is None:
            prompt = options.get("request")
        lm_inputs = {"prompt": prompt}
        if not isinstance(prompt, Request):
            lm_inputs["config"] = generation_options({**defaults, **options})
        for key in ("cache", "rollout_id"):
            if inputs.get(key) is not None:
                lm_inputs[key] = inputs[key]
        self.start("lm", call_id, instance, lm_inputs)

    def on_interpreter_execute_start(self, call_id, instance, inputs):
        self.start("interpreter", call_id, instance, inputs, name="execute")

    def on_interpreter_tool_call_start(self, call_id, instance, inputs):
        self.start("interpreter", call_id, instance, inputs, name="tool_call")

    def on_interpreter_startup_start(self, call_id, instance, inputs):
        self.start("interpreter", call_id, instance, inputs, name="startup")

    def on_interpreter_shutdown_start(self, call_id, instance, inputs):
        self.start("interpreter", call_id, instance, inputs, name="shutdown")

    on_module_end = on_tool_end = on_lm_end = on_interpreter_execute_end = on_interpreter_tool_call_end = end
    on_interpreter_startup_end = on_interpreter_shutdown_end = end

    def write(self, path, *, model, task, prediction, score=None):
        """Write a new file, never replacing an existing capture."""
        with self._lock:
            calls = [call.copy() for call in self.calls.values()]
            secrets = self._secrets.copy()
        if not calls or any("status" not in call for call in calls):
            raise ValueError("a capture needs a completed program invocation")
        seen = {calls[0]["id"]}
        for call in calls[1:]:
            if call["parent_id"] not in seen:
                raise ValueError("use a separate Capture for each program invocation")
            seen.add(call["id"])
        capture = {
            "format": CAPTURE_FORMAT,
            "dspy_version": dspy.__version__,
            "run_id": calls[0]["id"],
            "model": json_value(model),
            "task": json_value(task),
            "prediction": json_value(prediction),
            "score": json_value(score),
            "calls": calls,
            **completions_of(prediction),
        }
        capture = sanitize(capture, secrets=secrets)
        text = json.dumps(capture, indent=2, allow_nan=False) + "\n"
        with Path(path).open("x", encoding="utf-8") as file:
            file.write(text)
        print(f"{path}: {len(calls)} calls, score={capture['score']}")


class TemperatureQuestion(dspy.Signature):
    question: str = dspy.InputField()
    answer: str = dspy.OutputField()


def lookup_temperature(city: str, unit: str) -> str:
    """Look up the temperature in a synthetic weather dataset. Supports celsius only."""
    if unit.lower() != "celsius":
        raise ValueError(f"Unsupported unit: {unit}")
    return f"{city}: 17 °C"


BIO = "Avery Chen | Avery Chen is a fiction writer whose debut novel is The Rain Lantern."
CATALOG = "The Rain Lantern | This debut novel was first published in Lisbon, Portugal."


def search(query: str) -> list[str]:
    """Search the example's tiny synthetic document collection."""
    return [CATALOG] if "rain lantern" in query.casefold() else [BIO]


class ResearchHop(dspy.Module):
    """Two-hop search and note-taking, adapted from the DSPy Multi-Hop Research tutorial."""

    def __init__(self):
        self.search = dspy.Tool(search)
        self.generate_query = dspy.ChainOfThought(
            "claim, key_facts: list[str] -> followup_search_query",
        )
        self.append_notes = dspy.ChainOfThought(
            "claim, key_facts: list[str], new_search_results: list[str] -> new_key_facts",
        )

    def forward(self, claim):
        first = self.search(query=claim)
        notes = self.append_notes(claim=claim, key_facts=[], new_search_results=first)
        key_facts = [notes.new_key_facts]
        query = self.generate_query(claim=claim, key_facts=key_facts).followup_search_query
        return dspy.Prediction(key_facts=key_facts, retrieved_docs=first + self.search(query=query))


def recall(example, prediction, trace=None):
    found = {doc.split(" | ", 1)[0] for doc in prediction.retrieved_docs}
    return len(found.intersection(example.titles)) / len(example.titles)


def save_demo(capture, output_dir, program, model, task, prediction, score=None):
    if capture.calls:
        run_id = next(iter(capture.calls))
        capture.write(
            output_dir / f"{program}-{run_id}.json",
            model=model,
            task={**task, "program": program},
            prediction=prediction,
            score=score,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--output-dir", type=Path, default=Path("out/dspy/demo"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lm = dspy.LM(
        f"openai/{args.model}", api_base="https://api.openai.com/v1", max_tokens=400, cache=False, num_retries=0
    )

    capture = Capture()
    agent = dspy.ReAct(TemperatureQuestion, [lookup_temperature], max_iters=3)
    question = (
        "Check the temperature in Lakeview using the lookup tool, asking for kelvin first. "
        "If the tool says that unit is unsupported, retry with celsius and report what it returns."
    )
    prediction = None
    try:
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter(use_native_function_calling=True), callbacks=[capture]):
            prediction = agent(question=question)
    finally:
        save_demo(capture, args.output_dir, "react", lm.model, {"question": question}, prediction)

    capture = Capture()
    example = dspy.Example(
        claim="Avery Chen's first novel was published in Portugal.", titles=["Avery Chen", "The Rain Lantern"]
    ).with_inputs("claim")
    prediction, score = None, None
    try:
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter(), callbacks=[capture]):
            [result] = bootstrap_trace_data(ResearchHop(), [example], metric=recall, num_threads=1)
        prediction, score = result["prediction"], result["score"]
        # The bootstrap evaluator wraps forward's return value as (prediction, predictor trace).
        # Keep the scored prediction as the root output; nested calls were captured separately.
        next(iter(capture.calls.values())).update(outputs=json_value(prediction), **completions_of(prediction))
    finally:
        save_demo(capture, args.output_dir, "scored_multihop", lm.model, example.toDict(), prediction, score)

    print(f"LM requests: {len(lm.history)}; reported cost: ${sum(entry.get('cost') or 0 for entry in lm.history):.4f}")


if __name__ == "__main__":
    main()
