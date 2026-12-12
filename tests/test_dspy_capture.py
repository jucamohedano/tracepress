"""Offline round trips through DSPy callbacks, JSON, and the TracePress reader."""

import base64
import json
from datetime import datetime
from pathlib import Path

import dspy
import pytest
from dspy.utils import DummyLM
from fakes import FuncLM

import tracepress as tp


@pytest.fixture
def capture_class(monkeypatch):
    # The runnable example is not part of the installed tracepress package.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples.dspy_capture import Capture

    return Capture


def write_run(capture, path, *, prediction, task=None, score=None):
    capture.write(path, model="dummy", task=task or {}, prediction=prediction, score=score)
    return json.loads(path.read_text(encoding="utf-8"))


def assert_call_tree(trace):
    root, *descendants = trace["calls"]
    assert root["id"] == trace["run_id"]
    assert root["parent_id"] is None
    seen = {}
    for call in (root, *descendants):
        start = datetime.fromisoformat(call["started_at"])
        end = datetime.fromisoformat(call["finished_at"])
        assert start <= end
        assert call["id"] not in seen
        if call is not root:
            parent_start, parent_end = seen[call["parent_id"]]
            assert parent_start <= start <= end <= parent_end
        seen[call["id"]] = (start, end)


class EffectiveQuestion(dspy.Signature):
    """Return a typed answer and its evidence IDs."""

    question: str = dspy.InputField()
    accepted: bool = dspy.OutputField()
    evidence: list[int] = dspy.OutputField()


class Repeat(dspy.Module):
    signature = "question -> accepted, evidence"

    def __init__(self):
        super().__init__()
        self.ask = dspy.Predict("question -> answer")

    def forward(self, question):
        first = self.ask(question=question, signature=EffectiveQuestion, config={"n": 2, "temperature": 0.8})
        self.ask(question=question, signature=EffectiveQuestion)
        return first


def test_dynamic_signature_and_candidates(tmp_path, capture_class):
    first = {"accepted": True, "evidence": [2, 4]}
    second = {"accepted": False, "evidence": [8]}
    third = {"accepted": True, "evidence": [16]}
    capture = capture_class()
    task = {"question": "Record both candidates and the next call."}
    with dspy.context(lm=DummyLM([first, second, third]), adapter=dspy.ChatAdapter(), callbacks=[capture]):
        prediction = Repeat()(**task)
    path = tmp_path / "run.json"
    trace = write_run(capture, path, prediction=prediction, task=task)
    assert_call_tree(trace)
    root, *calls = trace["calls"]
    assert (root["name"], root["signature"]) == ("Repeat", "question -> accepted, evidence")
    predictors = [call for call in calls if call["name"] == "Predict"]
    assert len(predictors) == 2
    assert [p["parent_id"] for p in predictors] == [root["id"]] * 2
    assert [p["signature"] for p in predictors] == [EffectiveQuestion.signature] * 2
    assert [p["outputs"] for p in predictors] == [first, third]
    assert predictors[0]["completions"] == [first, second]
    assert trace["prediction"] == first
    assert trace["completions"] == [first, second]
    lm_calls = [call for call in calls if call["kind"] == "lm"]
    assert [call["parent_id"] for call in lm_calls] == [predictors[0]["id"]] * 2 + [predictors[1]["id"]]
    request = lm_calls[0]["inputs"]["prompt"]
    assert EffectiveQuestion.instructions in json.dumps(request["system"])
    assert request["config"]["temperature"] == 0.8
    assert lm_calls[0]["outputs"]["usage"]["total_tokens"] == 0
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        write_run(capture, path, prediction=prediction, task=task)
    assert path.read_bytes() == original

    (run,) = tp.read.dspy(path).runs.collect()
    assert run.prediction == first
    assert run.score is None and run.status == "ok"


def test_positional_input_and_predictor_subclass_steps(tmp_path, capture_class):
    class NamedPredict(dspy.Predict):
        pass

    class Program(dspy.Module):
        def __init__(self):
            super().__init__()
            self.ask = NamedPredict("question -> answer")

        def forward(self, question, /):
            return self.ask(question=question)

    capture = capture_class()
    question = "What is the answer?"
    with dspy.context(lm=DummyLM([{"answer": "offline"}]), adapter=dspy.ChatAdapter(), callbacks=[capture]):
        prediction = Program()(question)
    path = tmp_path / "run.json"
    trace = write_run(capture, path, prediction=prediction)

    root, predictor, request = trace["calls"]
    assert predictor["name"] == "NamedPredict" and predictor["is_predictor"] is True
    assert request["kind"] == "lm" and request["parent_id"] == predictor["id"]
    user, agent = tp.read.dspy(path).steps.collect()
    assert (user.source, user.call_id) == ("user", root["id"])
    assert json.loads(user.message)["args"] == [question]
    assert (agent.source, agent.call_id, agent.message) == ("agent", predictor["id"], prediction.answer)


def test_benchmark_repeated_question_keeps_each_attempt(tmp_path, capture_class):
    from examples.dspy_benchmarks import capture_case

    case = {"id": "algebra-1", "dataset": "offline", "question": "What is x if 2x = 4?", "answer": "2"}
    lm = DummyLM([{"plan": "Solve for x.", "answer": "4"}, {"plan": "Solve for x.", "answer": "2"}])
    capture_case(lm, case, "cot", tmp_path)
    capture_case(lm, case, "cot", tmp_path)

    runs = sorted(tp.read.dspy(tmp_path).runs.collect(), key=lambda row: row.prediction["answer"])
    assert len({r.run for r in runs}) == len(runs) == 2
    assert [(r.task_id, r.question, r.status) for r in runs] == [(case["id"], case["question"], "ok")] * 2
    assert [(r.prediction["answer"], r.score) for r in runs] == [("2", 1.0), ("4", 0.0)]


_SECRET = "synthetic-tracepress-environment-credential"
_CONFIG_SECRET = "synthetic-tracepress-predictor-credential"
_INLINE_MEDIA = base64.b64encode(b"synthetic DSPy image marker").decode()


class PictureQuestion(dspy.Signature):
    question: str = dspy.InputField()
    image: dspy.Image = dspy.InputField()
    answer: str = dspy.OutputField()


def lookup(unit: str) -> str:
    if unit == "kelvin":
        raise ValueError(f"Unsupported unit (test credential {_SECRET})")
    return "17 celsius"


class LookupPicture(dspy.Module):
    def __init__(self):
        super().__init__()
        self.lookup = dspy.Tool(lookup)
        self.answer = dspy.Predict(PictureQuestion)

    def forward(self, *, question, image, recover):
        try:
            reading = self.lookup(unit="kelvin")
        except ValueError:
            if not recover:
                raise
            reading = self.lookup(unit="celsius")
        return self.answer(question=f"{question} {reading}", image=image, config={"temperature": 0.4})


def analyze_steps(source):
    received = []

    def analysis(fields):
        received.append(fields["step"])
        return {"summary": "observed"}

    summaries = source.steps.lm_map("step -> summary", lm=FuncLM(analysis)).collect()
    assert len(summaries) == len(received) > 0
    assert all(row.summary == "observed" for row in summaries)
    return "\n".join(received)


@pytest.mark.parametrize("recover", [False, True])
def test_errors_scores_and_sensitive_data(tmp_path, monkeypatch, capture_class, recover):
    monkeypatch.setenv("TRACEPRESS_TEST_API_KEY", _SECRET)
    path = tmp_path / "run.json"
    data_url = f"data:image/png;base64,{_INLINE_MEDIA}"
    image = dspy.Image(data_url)
    task = {"image": {"type": "image", "filename": "offline.png", "data": data_url}}
    kwargs = {"question": "What did the lookup return?", "image": image, "recover": recover}
    capture = capture_class()
    program = LookupPicture()
    with dspy.context(lm=DummyLM([{"answer": "17 celsius"}]), adapter=dspy.ChatAdapter(), callbacks=[capture]):
        if recover:
            prediction = program(**kwargs)
        else:
            with pytest.raises(ValueError, match="Unsupported unit"):
                program(**kwargs)
            prediction = None
    score = 0 if recover else None
    trace = write_run(capture, path, prediction=prediction, task=task, score=score)
    assert trace["task"]["image"] == {"type": "image", "filename": "offline.png", "data": "[media omitted]"}
    assert_call_tree(trace)
    tool_calls = [call for call in trace["calls"] if call["kind"] == "tool"]
    assert [c["status"] for c in tool_calls] == (["error", "ok"] if recover else ["error"])
    assert tool_calls[0]["error"]["type"] == "ValueError"
    assert "Unsupported unit" in tool_calls[0]["error"]["message"]
    if recover:
        assert tool_calls[1]["outputs"] == "17 celsius"
    for sentinel in (_SECRET, _INLINE_MEDIA):
        assert sentinel not in path.read_text(encoding="utf-8")

    source = tp.read.dspy(path)
    (run,) = source.runs.collect()
    assert run.task == trace["task"]
    assert run.score == score
    assert run.status == ("ok" if recover else "error")
    assert run.error == (None if recover else tool_calls[0]["error"])
    rendered = analyze_steps(source)
    assert "Unsupported unit" in rendered
    if recover:
        assert "17 celsius" in rendered
        assert "kelvin" in rendered
    for sentinel in (_SECRET, _INLINE_MEDIA):
        assert sentinel not in rendered


def test_rejected_lm_client_config_is_not_persisted(tmp_path, capture_class):
    capture = capture_class()
    lm = DummyLM([{"answer": "offline"}])
    # A custom DSPy engine declines connection settings. The callbacks still see the attempted call.
    config = {"api_key": _CONFIG_SECRET, "extra_headers": {"X-Request-ID": dspy.__version__.split(".")[0]}}
    with (
        dspy.context(lm=lm, adapter=dspy.ChatAdapter(), callbacks=[capture]),
        pytest.raises(ValueError, match="custom engine"),
    ):
        dspy.Predict("question -> answer")(question=f"Offline test {_CONFIG_SECRET}.", config=config)
    path = tmp_path / "invalid-config.json"
    trace = write_run(capture, path, prediction=None)
    assert_call_tree(trace)
    assert _CONFIG_SECRET not in path.read_text(encoding="utf-8")
    source = tp.read.dspy(path)
    (run,) = source.runs.collect()
    assert run.dspy_version == dspy.__version__
    assert run.status == "error"
    assert run.score is None
    rendered = analyze_steps(source)
    assert "custom engine" in rendered
    assert _CONFIG_SECRET not in rendered


def reward(_inputs, prediction):
    return float(prediction.answer == "right")


@pytest.mark.parametrize("wrapper", [dspy.BestOfN, dspy.Refine])
def test_sampling_wrappers_preserve_observed_attempts(tmp_path, capture_class, wrapper):
    scripted = [{"answer": "wrong"}]
    if wrapper is dspy.Refine:
        scripted.append({"discussion": "Retry.", "advice": {"self": "Check your answer."}})
    scripted.append({"answer": "right"})
    program = wrapper(dspy.Predict("question -> answer"), N=2, reward_fn=reward, threshold=1.0)
    capture = capture_class()
    with dspy.context(lm=DummyLM(scripted), adapter=dspy.ChatAdapter(), callbacks=[capture]):
        prediction = program(question="What is the right answer?")
    path = tmp_path / "run.json"
    trace = write_run(capture, path, prediction=prediction)
    assert_call_tree(trace)
    root, *children = trace["calls"]
    assert root["name"] == wrapper.__name__
    attempts = [c["outputs"] for c in children if c["name"] == "Predict" and c["parent_id"] == root["id"]]
    if wrapper is dspy.Refine:
        assert len(attempts) == 3
        assert attempts[1]["discussion"] == "Retry."
    else:
        assert len(attempts) == 2
    assert attempts[0] == {"answer": "wrong"}
    assert attempts[-1] == {"answer": "right"}
    (run,) = tp.read.dspy(path).runs.collect()
    assert run.prediction == attempts[-1]
    assert run.score is None  # The wrapper's internal reward is not an eval score.


class ParallelQuestions(dspy.Module):
    def __init__(self):
        super().__init__()
        self.ask = dspy.Predict("question -> answer")

    def forward(self):
        parallel = dspy.Parallel(num_threads=2, disable_progress_bar=True)
        return parallel([(self.ask, {"question": q}) for q in ("first", "second")])


def test_parallel_predictors_keep_the_program_root(tmp_path, capture_class):
    capture = capture_class()
    answers = {"first": {"answer": "one"}, "second": {"answer": "two"}}
    with dspy.context(lm=DummyLM(answers), adapter=dspy.ChatAdapter(), callbacks=[capture]):
        prediction = ParallelQuestions()()
    path = tmp_path / "parallel.json"
    trace = write_run(capture, path, prediction=prediction)
    assert_call_tree(trace)
    root, *children = trace["calls"]
    assert root["name"] == "ParallelQuestions"
    # Parallel itself is not a Module and does not emit a callback. Its tasks keep the nearest observed parent.
    predictors = [c for c in children if c["name"] == "Predict"]
    assert len(predictors) == 2
    assert all(c["parent_id"] == root["id"] for c in predictors)
    assert {c["outputs"]["answer"] for c in predictors} == {"one", "two"}
    (run,) = tp.read.dspy(path).runs.collect()
    assert run.prediction == list(answers.values())
