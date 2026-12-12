import json

import pytest

import tracepress as tp
from tracepress.rows import Closed, RowAdded


def _call(id_, parent_id, name, kind="module", **fields):
    return {
        "id": id_,
        "parent_id": parent_id,
        "kind": kind,
        "name": name,
        "inputs": {"args": [], "kwargs": {}},
        "outputs": None,
        "status": "ok",
        "error": None,
        **fields,
    }


def _trace(run_id, name="Predict", **fields):
    return {
        "format": "tracepress.dspy.v1",
        "run_id": run_id,
        "dspy_version": "3.5.0",
        "task": {},
        "prediction": None,
        "calls": [_call(run_id, None, name)],
        **fields,
    }


def _write(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture
def traces(tmp_path):
    task = {"id": 7, "dataset": "facts", "claim": "Venus has no moons.", "program": "verify", "gold": True}
    prediction = {"supported": True, "citations": [1, 2], "confidence": 0.9}
    success = _trace(
        "run-a",
        model="example/verify-mini",
        task=task,
        prediction=prediction,
        score=0,
        calls=[
            _call(
                "run-a",
                None,
                "Verify",
                started_at="2026-01-01T00:00:00Z",
                finished_at="2026-01-01T00:00:05Z",
                inputs={"args": [], "kwargs": {"claim": task["claim"]}},
                outputs=prediction,
            ),
            _call("tool-a", "run-a", "search", "tool", outputs=[{"id": 1, "text": "No moons."}]),
            _call("predict-a", "run-a", "Predict", signature="claim, passages -> supported, citations"),
            _call("lm-a", "predict-a", "LM", "lm", model="example/verify-mini", finished_at="2026-01-01T00:00:04Z"),
        ],
    )
    interpreter_error = {"type": "CodeExecutionError", "message": "Division by zero"}
    lm_error = {"type": "TimeoutError", "message": "Request timed out"}
    failure = _trace(
        "run-b",
        task={"question": "How many rings does Mars have?"},
        calls=[
            _call("run-b", None, "RLM", status="error", error=lm_error, signature="question -> answer"),
            _call("interp-b", "run-b", "execute", "interpreter", status="error", error=interpreter_error),
            _call("predict-b", "run-b", "Predict", status="error", error=lm_error, signature="history -> code"),
            _call("lm-b", "predict-b", "LM", "lm", status="error", error=lm_error),
        ],
    )
    _write(tmp_path / "01-success.json", success)
    _write(tmp_path / "02-failure.json", failure)
    (tmp_path / "notes.txt").write_text("not a trace", encoding="utf-8")
    (tmp_path / "nested").mkdir()
    _write(tmp_path / "nested" / "ignored.json", _trace("ignored"))
    return tmp_path, success, failure


def test_runs_and_calls(traces):
    path, success, failure = traces
    source = tp.read.dspy(path)
    assert source.bounded
    assert source.runs.schema.levels == ("run",)
    assert source.calls.schema.levels == ("run", "call")
    ok, err = source.runs.collect()
    assert ok.key == (("run", "run-a"),)
    assert err.key == (("run", "run-b"),)
    assert ok.values == {
        "program": "verify",
        "model": "example/verify-mini",
        "dspy_version": "3.5.0",
        "task": success["task"],
        "task_id": 7,
        "dataset": "facts",
        "question": "Venus has no moons.",
        "score": 0.0,
        "prediction": success["prediction"],
        "completions": None,
        "status": "ok",
        "error": None,
        "started_at": "2026-01-01T00:00:00Z",
        "finished_at": "2026-01-01T00:00:05Z",
        "n_calls": 4,
    }
    assert type(ok.score) is float
    assert ok.prediction["supported"] is True
    assert err.program == "RLM"
    assert err.question == failure["task"]["question"]
    assert err.model is err.task_id is err.dataset is err.score is err.prediction is None
    assert err.status == "error"
    assert err.error == failure["calls"][0]["error"]

    steps = source.calls.collect()
    assert [r.key for r in steps] == [(*k, ("call", n)) for k in (ok.key, err.key) for n in range(1, 5)]
    assert [(r.call_id, r.parent_call_id, r.kind) for r in steps] == [
        ("run-a", None, "module"),
        ("tool-a", "run-a", "tool"),
        ("predict-a", "run-a", "module"),
        ("lm-a", "predict-a", "lm"),
        ("run-b", None, "module"),
        ("interp-b", "run-b", "interpreter"),
        ("predict-b", "run-b", "module"),
        ("lm-b", "predict-b", "lm"),
    ]
    assert steps[1].outputs == [{"id": 1, "text": "No moons."}]
    assert steps[2].signature == "claim, passages -> supported, citations"
    assert steps[3].values == {
        "call_id": "lm-a",
        "depth": 2,
        "instructions": None,
        "completions": None,
        "parent_call_id": "predict-a",
        "kind": "lm",
        "name": "LM",
        "signature": None,
        "model": "example/verify-mini",
        "started_at": None,
        "timestamp": "2026-01-01T00:00:04Z",
        "inputs": {"args": [], "kwargs": {}},
        "outputs": None,
        "status": "ok",
        "error": None,
    }
    assert steps[5].error == failure["calls"][1]["error"]
    assert steps[7].status == "error"
    assert steps[7].error == failure["calls"][3]["error"]
    assert set(source.runs.schema.columns or ()) == set(ok.values)
    assert set(source.calls.schema.columns or ()) == set(steps[3].values)


@pytest.mark.asyncio
@pytest.mark.parametrize("table, n_rows", [("runs", 1), ("calls", 4), ("steps", 3)])
async def test_exact_run_closures(traces, table, n_rows):
    path, *_ = traces
    events = [event async for event in tp.read.dspy(path).events(table)]
    expected = []
    for run_id in ("run-a", "run-b"):
        prefix = (("run", run_id),)
        expected.extend(
            (RowAdded, (*prefix, (table[:-1], i)) if table != "runs" else prefix) for i in range(1, n_rows + 1)
        )
        expected.append((Closed, prefix))
    assert [(type(e), e.prefix if isinstance(e, Closed) else e.row.key) for e in events] == expected


def test_run_reduction_agrees_with_replay(traces):
    path, *_ = traces

    def reduce(source):
        return (
            source.calls.group_by("run")
            .reduce(
                lambda rows: {"calls": [r.call_id for r in rows], "errors": sum(r.status == "error" for r in rows)},
                columns={"calls": list, "errors": int},
            )
            .collect()
        )

    src = tp.read.dspy(path)
    batch = reduce(src)
    assert [(r.run, r.calls, r.errors) for r in batch] == [
        ("run-a", ["run-a", "tool-a", "predict-a", "lm-a"], 0),
        ("run-b", ["run-b", "interp-b", "predict-b", "lm-b"], 4),
    ]
    for seed in range(3):
        assert reduce(tp.replay(src, seed=seed, shuffle_within=4, duplicates=1.0)) == batch


def test_missing_paths(tmp_path):
    (tmp_path / "notes.txt").write_text("not JSON", encoding="utf-8")
    for path in (tmp_path / "missing.json", tmp_path):
        with pytest.raises(FileNotFoundError):
            tp.read.dspy(path)


def test_single_unscored_trace(tmp_path):
    path = _write(tmp_path / "single.json", _trace("single", prediction=[False, {"count": 2}]))
    (row,) = tp.read.dspy(str(path)).runs.collect()
    assert row.prediction == [False, {"count": 2}]
    assert row.score is None


@pytest.mark.asyncio
async def test_files_are_read_lazily(tmp_path):
    _write(tmp_path / "01-valid.json", _trace("first"))
    second = tmp_path / "02-malformed.json"
    second.write_text("{", encoding="utf-8")

    events = aiter(tp.read.dspy(tmp_path).events("runs"))
    row = await anext(events)
    assert isinstance(row, RowAdded)
    assert row.row.key == (("run", "first"),)
    assert await anext(events) == Closed(row.row.key)
    with pytest.raises(ValueError) as error:
        await anext(events)
    assert str(second) in str(error.value)


@pytest.mark.parametrize(
    "override",
    [
        {"format": "tracepress.dspy.v2"},
        {"task": []},
        {"score": True},
        {"calls": []},
        {"calls": [_call("wrong", None, "Predict")]},
        {"calls": [_call("bad", "orphan", "Predict")]},
        {"calls": [_call("bad", None, "Predict"), _call("other-root", None, "Predict")]},
        {"calls": [_call("bad", None, "Predict"), _call("bad", "bad", "Predict")]},
        {"calls": [_call("bad", None, "Predict"), _call("child", "orphan", "Predict")]},
        {
            "calls": [
                _call("bad", None, "Predict"),
                _call("child", "later", "Predict"),
                _call("later", "bad", "Predict"),
            ]
        },
    ],
    ids=[
        "unsupported",
        "task",
        "score",
        "empty",
        "root-id",
        "root-parent",
        "extra-root",
        "duplicate",
        "orphan",
        "forward",
    ],
)
def test_invalid_exports_mention_path(tmp_path, override):
    path = _write(tmp_path / "invalid.json", _trace("bad", **override))
    with pytest.raises(ValueError) as error:
        tp.read.dspy(path).steps.collect()
    assert str(path) in str(error.value)


def test_unversioned_exports_are_rejected(tmp_path):
    trace = _trace("unversioned")
    del trace["format"]
    path = _write(tmp_path / "unversioned.json", trace)
    with pytest.raises(ValueError) as error:
        tp.read.dspy(path).runs.collect()
    assert str(path) in str(error.value)


def test_directory_rejects_repeated_run_ids(tmp_path):
    trace = _trace("repeat")
    _write(tmp_path / "01.json", trace)
    path = _write(tmp_path / "02.json", trace)
    with pytest.raises(ValueError) as error:
        tp.read.dspy(tmp_path).runs.collect()
    assert str(path) in str(error.value)


def test_scrub_sensitive_fields_and_echoes_on_read(tmp_path):
    marker = "TEST_SECRET_SENTINEL"
    media = "data:image/png;base64,IMAGE_SENTINEL"
    trace = _trace(
        "failed",
        task={"question": media},
        calls=[
            _call(
                "failed",
                None,
                "Predict",
                inputs={"config": {"api_key": marker}},
                outputs={marker: [media]},
                status="error",
                error={"message": f"Failure with {marker}"},
            )
        ],
    )
    src = tp.read.dspy(_write(tmp_path / "sensitive.json", trace))
    for table in src.tables():
        payload = json.dumps([row.values for row in src.table(table).collect()])
        assert marker not in payload and "IMAGE_SENTINEL" not in payload


def test_normalized_actions_and_drilldown(traces):
    path, *_ = traces
    src = tp.read.dspy(path)
    steps = src.steps.join(src.runs, on="run", columns=["program", "score"]).collect()
    assert [(s.source, s.call_id) for s in steps[:3]] == [
        ("user", "run-a"),
        ("agent", "tool-a"),
        ("agent", "predict-a"),
    ]
    assert steps[0].message == "Venus has no moons."
    assert steps[1].program == "verify" and steps[1].score == 0
    assert steps[2].model_name == "example/verify-mini"
    assert all(s.source in ("agent", "user") for s in steps)
    tool, interpreter = src.tool_calls.collect()
    assert tool.key == (("run", "run-a"), ("step", 2), ("call", 0))
    assert tool.name == "search" and json.loads(tool.result)[0]["text"] == "No moons."
    assert interpreter.is_error and interpreter.call_id == "interp-b"
    joined = src.steps.join(src.runs, on="run", columns=["question"])
    counts = joined.group_by("run").reduce(lambda rs: {"n": len(rs)}, columns={"n": int}).collect(lineage=True)
    assert counts[1].inputs()[1].call_id == interpreter.call_id


@pytest.mark.parametrize("table", ["steps", "tool_calls"])
def test_projection_replay(traces, table):
    src = tp.read.dspy(traces[0])

    def reduce(source):
        return (
            source.table(table)
            .group_by("run")
            .reduce(lambda rs: {"ids": [r.call_id for r in rs]}, columns={"ids": list})
            .collect()
        )

    expected = reduce(src)
    for seed in range(3):
        assert reduce(tp.replay(src, seed=seed, shuffle_within=4, duplicates=0.3)) == expected


def test_recursive_rlm_keeps_bridge_calls_out_of_actions(tmp_path):
    def bridge(id_, name, **kwargs):
        return _call(id_, "outer", "tool_call", "interpreter", inputs={"tool_name": name}, **kwargs)

    calls = [
        _call("root", None, "RLM"),
        _call("outer", "root", "execute", "interpreter", inputs={"code": "inner(question='ping')"}),
        bridge("setup", "__dspy_interpreter__"),
        _call("boot", "setup", "execute", "interpreter", inputs={"variables": {"__dspy_spec": {}}}),
        bridge("request", "__dspy_lm__"),
        _call("model", "request", "LM", "lm", outputs={"message": "Submit pong"}),
        bridge("trace", "__dspy_trace__"),
        bridge("invoke", "__dspy_interpreter__"),
        _call("inner", "invoke", "execute", "interpreter", outputs={"final": {"answer": "pong"}}),
        bridge("failed", "__dspy_interpreter__", status="error", error={"message": "shutdown failed"}),
    ]
    src = tp.read.dspy(_write(tmp_path / "rlm.json", _trace("root", calls=calls)))
    raw, steps, tools = tp.collect(src.calls, src.steps, src.tool_calls)
    assert [r.call_id for r in raw] == [c["id"] for c in calls]
    assert [s.call_id for s in steps] == ["outer", "model", "inner", "failed"]
    assert steps[-1].source == "system" and "shutdown failed" in steps[-1].observation
    assert [t.call_id for t in tools] == ["outer", "inner"]
    assert json.loads(tools[-1].result) == {"final": {"answer": "pong"}}
