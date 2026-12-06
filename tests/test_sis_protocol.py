import json

import pytest

from uav_codemem.benchmarks.sis_qa import (
    CODE_MAX_NEW_TOKENS,
    CODE_PROTOCOL_VERSION,
    QACodeRuntime,
    QAProtocolError,
    code_question_prompt,
    episodic_view,
    run_code,
    strip_code,
)
from uav_codemem.store import EventStore

READ = "rows = mem.history(kind='task', limit=100)\n"
RETURN = "ReturnAnswer('B', evidence_ids([rows[0]]))"


@pytest.fixture
def view(tmp_path):
    store = EventStore(tmp_path / "dev.sqlite")
    records = [
        {
            "record_id": f"w{i}",
            "start_frame": 10 * i,
            "end_frame": 10 * i + 9,
            "summary": "bridge" if i != 1 else "tower",
            "action": "left" if i == 0 else "right",
        }
        for i in range(3)
    ]
    yield episodic_view(store, "synthetic-not-sis", records)
    store.close()


def execute(code, view):
    return QACodeRuntime(["w0", "w1", "w2"]).run(code, view)


@pytest.mark.parametrize(
    "code,error",
    [
        ("ReturnAnswer('A', ['w0'])", "MEMORY_NOT_READ"),
        (READ + "ReturnAnswer('A', rows)", "EVIDENCE_TYPE"),
        (READ + "ReturnAnswer('A', [w2])", "UNKNOWN_NAME"),
        (READ + "ReturnAnswer('A', ['absent'])", "UNKNOWN_EVIDENCE"),
        ("rows = mem.history(limit=1)\nReturnAnswer('A', ['w0'])", "UNREAD_EVIDENCE"),
        ("rows = mem.history(limit=0)\nReturnAnswer('A', ['w0'])", "MEMORY_NOT_READ"),
        (READ + "ReturnAnswer('A', ['w0', 'w0'])", "DUPLICATE_EVIDENCE"),
        (READ + "ReturnAnswer('a', ['w0'])", "ANSWER_TYPE"),
        (READ + "ReturnAnswer('A')", "ARGUMENTS"),
        (READ + "ReturnAnswer(answer='A', evidence=['w0'])", "ARGUMENTS"),
        (READ + "ReturnAnswer('A', evidence_ids(rows[0]))", "EVIDENCE_TYPE"),
        (READ + "ReturnAnswer('A', evidence_ids([]))", "EVIDENCE_TYPE"),
        (READ + "ReturnAnswer('A', ['w0'])\nx = 1", "OUTPUT_POSITION"),
        (READ + "if True:\n    ReturnAnswer('A', ['w0'])", "OUTPUT_POSITION"),
        (READ + "if False:\n    ReturnAnswer('A', ['w0'])\n" + RETURN, "OUTPUT_COUNT"),
        (READ + "if False:\n    import os\n" + RETURN, "UNSUPPORTED_SYNTAX"),
        (READ + "if False:\n    exec('1')\n" + RETURN, "UNSUPPORTED_CALL"),
        (READ + "evidence_ids = 'shadowed'\n" + RETURN, "RESERVED_NAME"),
        (READ + "ReturnAnswer = 'shadowed'\n" + RETURN, "RESERVED_NAME"),
        (READ + "rows.extend(rows)\n" + RETURN, "UNSUPPORTED_CALL"),
        (READ + "selected = {r['record_id'] for r in rows}\n" + RETURN, "UNSUPPORTED_SYNTAX"),
        (READ + "selected = rows[99]\n" + RETURN, "VALUE_ERROR"),
        (READ + "rows[99] = {}\n" + RETURN, "VALUE_ERROR"),
        (READ + "x = 1 / 0\n" + RETURN, "VALUE_ERROR"),
        (READ + "ReturnAnswer('A', evidence_ids(rows, unexpected=True))", "ARGUMENTS"),
        (READ + "ReturnAnswer('A', evidence_ids([{'record_id': 'invented'}]))", "UNKNOWN_EVIDENCE"),
        (READ + "rows = mem.history(limit=1, limit=2)\n" + RETURN, "ARGUMENTS"),
        (READ + "ReturnAnswer(*['A', ['w0']])", "ARGUMENTS"),
        ("A", "OUTPUT_COUNT"),
    ],
)
def test_actionable_answer_blind_errors(code, error, view):
    with pytest.raises(QAProtocolError) as caught:
        execute(code, view)
    diagnostic = caught.value.diagnostic()
    assert diagnostic["code"] == error
    assert diagnostic["hint"] and "answer_label" not in json.dumps(diagnostic)


def test_bounded_filter_and_computation(view):
    code = (
        READ
        + """selected = []
count = 0
for r in rows:
    if r['end_frame'] < 20 and 'bridge' in r['summary']:
        selected = selected + [r]
        count = count + 1
answer = 'A'
if count == 1:
    answer = 'B'
ReturnAnswer(answer, evidence_ids(selected))"""
    )
    result = execute(code, view)
    assert result["decision"] == {"kind": "answer", "answer": "B", "evidence_ids": ["w0"]}
    assert result["read_record_ids"] == ["w0", "w1", "w2"]
    assert result["memory_reads"] == 1
    assert result["protocol_version"] == CODE_PROTOCOL_VERSION


def test_summary_and_nested_get_do_not_double_execute_reads(view):
    code = "rows = mem.summary().get('history', [])\n" + RETURN
    assert execute(code, view)["memory_reads"] == 1


def test_evidence_ids_deduplicates_without_selecting_an_answer(view):
    result = execute(READ + "ReturnAnswer('D', evidence_ids([rows[0], rows[0], rows[2]]))", view)
    assert result["decision"]["evidence_ids"] == ["w0", "w2"]
    assert result["decision"]["answer"] == "D"


def test_cell_and_snapshot_isolation(view):
    runtime = QACodeRuntime(["w0", "w1", "w2"])
    first = runtime.run(READ + "answer = 'B'\nrows[0]['summary'] = 'mutated'\n" + RETURN, view)
    assert view.history()[0]["summary"] == "bridge"
    with pytest.raises(QAProtocolError, match="UNKNOWN_NAME"):
        runtime.run(READ + "ReturnAnswer(answer, ['w0'])", view)
    assert first["decision"]["answer"] == "B"


def test_operation_and_source_budgets(view):
    runtime = QACodeRuntime(["w0", "w1", "w2"])
    runtime.max_operations = 10
    with pytest.raises(QAProtocolError, match="budget"):
        runtime.run(READ + "for r in rows:\n    x = r['summary']\n" + RETURN, view)
    with pytest.raises(QAProtocolError, match="PROGRAM_SIZE"):
        execute("#" * 12001, view)
    with pytest.raises(QAProtocolError, match="SYNTAX"):
        execute(READ + "ReturnAnswer(", view)


@pytest.mark.parametrize("statement", ["x = 2 ** 100", "x = rows[:1]", "x = {**rows[0]}"])
def test_unreachable_unsupported_operations_are_rejected(statement, view):
    with pytest.raises(QAProtocolError, match="UNSUPPORTED_SYNTAX"):
        execute(READ + "if False:\n    " + statement + "\n" + RETURN, view)


def test_ast_and_evidence_size_limits(view, tmp_path):
    with pytest.raises(QAProtocolError, match="AST_BUDGET"):
        execute(READ + "x = " + "- " * 70 + "1\n" + RETURN, view)
    with pytest.raises(QAProtocolError, match="AST_BUDGET"):
        execute(READ + "x = 1\n" * 400 + RETURN, view)
    store = EventStore(tmp_path / "many.sqlite")
    try:
        records = [{"record_id": f"r{i}", "end_frame": i} for i in range(11)]
        many = episodic_view(store, "eleven-records", records)
        with pytest.raises(QAProtocolError, match="EVIDENCE_TYPE"):
            QACodeRuntime([r["record_id"] for r in records]).run(
                READ + "ReturnAnswer('A', evidence_ids(rows))", many
            )
    finally:
        store.close()


@pytest.mark.parametrize(
    "response",
    [
        "Here is the code:\n```python\nx = 1\n```",
        "```python\nx = 1\n```\n```python\nx = 2\n```",
        "```javascript\nx = 1\n```",
        "```python\nx = 1",
    ],
)
def test_response_does_not_silently_discard_prose_or_cells(response):
    with pytest.raises(QAProtocolError, match="RESPONSE_FORMAT"):
        strip_code(response)


@pytest.mark.parametrize("response", ["x = 1", "```python\nx = 1\n```", "```\nx = 1\n```"])
def test_single_response_formats(response):
    assert strip_code(response) == "x = 1"


class FakeModel:
    def __init__(self, responses):
        self.responses, self.prompts, self.budgets = iter(responses), [], []

    def generate(self, frames, prompt, max_new_tokens):
        self.prompts.append(prompt)
        self.budgets.append(max_new_tokens)
        return {
            "text": next(self.responses),
            "usage": {"input_tokens": 100, "output_tokens": 10, "latency_s": 0.1},
        }


@pytest.mark.parametrize(
    "bad,error",
    [
        ("ReturnAnswer('A', ['w0'])", "MEMORY_NOT_READ"),
        (READ + "ReturnAnswer('A', rows)", "EVIDENCE_TYPE"),
        (READ + "ReturnAnswer('A', [w2])", "UNKNOWN_NAME"),
        ("Text\n```python\nx = 1\n```", "RESPONSE_FORMAT"),
    ],
)
def test_one_answer_blind_repair(bad, error, view):
    model = FakeModel([bad, READ + RETURN])
    result = run_code(model, [], "public input only", view, ["w0", "w1", "w2"])
    assert result["answer"] == "B" and result["fallback"] is False
    assert result["attempts"][0]["diagnostic"]["code"] == error
    assert "REPAIR_FEEDBACK_JSON" in model.prompts[1]
    assert result["usage"]["input_tokens"] == 200
    assert model.budgets == [CODE_MAX_NEW_TOKENS] * 2


def test_failed_cells_never_become_bare_answer_fallback(view):
    model = FakeModel(["A", "B"])
    result = run_code(model, [], "public input", view, ["w0", "w1", "w2"])
    assert result["answer"] is None and result["evidence_ids"] == []
    assert result["fallback"] is False and len(result["attempts"]) == 2


def test_code_prompt_has_no_gold_or_conflicting_qa_output_instruction():
    row = {
        "question": "Which object?",
        "options": {"A": "bridge", "B": "tower"},
        "answer": "SECRET_GOLD",
        "question_id": "dev",
        "video_name": "dev.mp4",
        "task_type": "dev",
    }
    prompt = code_question_prompt(row, [])
    assert "SECRET_GOLD" not in prompt
    assert "Only output the letter" not in prompt
    assert CODE_PROTOCOL_VERSION in prompt and "cite(selected_rows)" in prompt


def test_cite_has_the_same_explicit_provenance_checks(view):
    assert execute(READ + "ReturnAnswer('A', cite(rows))", view)["decision"]["evidence_ids"] == [
        "w0",
        "w1",
        "w2",
    ]
    with pytest.raises(QAProtocolError, match="MEMORY_NOT_READ"):
        execute("ReturnAnswer('A', cite([{'record_id': 'w0'}]))", view)
    with pytest.raises(QAProtocolError, match="RESERVED_NAME"):
        execute(READ + "cite = []\n" + RETURN, view)


def test_frozen_synthetic_runner_and_resume(tmp_path):
    from collections import Counter

    from uav_codemem.benchmarks.sis_protocol_dev import evaluate, synthetic_cases

    cases = synthetic_cases()
    assert len(cases) == 12
    assert Counter(c["answer"] for c in cases) == dict.fromkeys("ABCD", 3)
    model = FakeModel([READ + f"ReturnAnswer('{case['answer']}', evidence_ids([rows[0]]))" for case in cases])
    model.health = {"kind": "vision", "model": "synthetic-fake", "device": "cpu"}
    report = evaluate(tmp_path, model)
    assert report["first_pass_valid"] == report["final_valid"] == report["correct"] == 12
    assert all('"answer"' not in p.split("INPUT_DATA_JSON")[1] for p in model.prompts)
    resumed = evaluate(tmp_path, model)
    assert resumed == report and len(model.prompts) == 12
    with pytest.raises(ValueError, match="Configuration differs"):
        evaluate(tmp_path, model, repairs=0)


def test_runner_checks_foreign_and_duplicate_resume_keys():
    from uav_codemem.benchmarks.sis_protocol_dev import summarize, synthetic_cases

    cases = synthetic_cases()
    with pytest.raises(ValueError, match="foreign"):
        summarize(cases, [{"question_id": "SIS_test_question"}], {})
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(cases, [{"question_id": cases[0]["question_id"]}] * 2, {})


@pytest.mark.parametrize(
    "body,answer,evidence",
    [
        (
            "selected = [r for r in rows if 'bridge' in r['summary']]\n"
            + "answer = 'C' if len(selected) == 2 else 'A'\nReturnAnswer(answer, evidence_ids(selected))",
            "C",
            ["w0", "w2"],
        ),
        (
            "n = sum(1 for r in rows if 'bridge' in r['summary'])\n"
            + "ReturnAnswer('B' if n == 2 else 'A', evidence_ids(rows))",
            "B",
            ["w0", "w1", "w2"],
        ),
        ("r = latest(rows, field='end_frame')\nReturnAnswer('D', evidence_ids([r]))", "D", ["w2"]),
        ("r = earliest(rows, field='start_frame')\nReturnAnswer('A', evidence_ids([r]))", "A", ["w0"]),
        (
            "r = next((r for r in rows if 'tower' in r['summary']), None)\n"
            + "ReturnAnswer('B', evidence_ids([r]))",
            "B",
            ["w1"],
        ),
        (
            "names = unique([r['summary'] for r in rows])\n"
            + "ReturnAnswer('C' if len(names) == 2 else 'A', evidence_ids(rows))",
            "C",
            ["w0", "w1", "w2"],
        ),
        (
            "selected = []\nn = 0\nfor r in rows:\n    if 'bridge' in r['summary']:\n"
            + "        selected.append(r)\n        n += 1\n"
            + "ReturnAnswer('B' if n == 2 else 'A', evidence_ids(selected))",
            "B",
            ["w0", "w2"],
        ),
        (
            "found = any('bridge' in r['summary'] for r in rows)\n"
            + "complete = all('record_id' in r for r in rows)\n"
            + "ReturnAnswer('A' if found and complete else 'D', evidence_ids(rows))",
            "A",
            ["w0", "w1", "w2"],
        ),
    ],
)
def test_bounded_common_query_idioms(body, answer, evidence, view):
    result = execute(READ + body, view)
    assert result["decision"]["answer"] == answer
    assert result["decision"]["evidence_ids"] == evidence


def test_comprehensions_have_local_scope_and_respect_budgets(view):
    code = (
        READ
        + "r = 'outside'\nselected = [r for r in rows]\nReturnAnswer('A' if r == 'outside' else 'B', evidence_ids(selected))"
    )
    assert execute(code, view)["decision"]["answer"] == "A"
    with pytest.raises(QAProtocolError, match="ITERATION_BUDGET"):
        execute(READ + "items = range(100) + [100]\nx = [i for i in items]\n" + RETURN, view)
    runtime = QACodeRuntime(["w0", "w1", "w2"])
    runtime.max_operations = 40
    with pytest.raises(QAProtocolError, match="budget"):
        runtime.run(READ + "x = [i for i in range(100)]\n" + RETURN, view)


@pytest.mark.parametrize(
    "body,error",
    [
        ("x = (r for r in rows)", "UNSUPPORTED_SYNTAX"),
        ("x = [a for a in rows for b in rows]", "UNSUPPORTED_SYNTAX"),
        ("x = next(rows)", "ARGUMENTS"),
        ("x = sum(['not numeric'])", "VALUE_ERROR"),
        ("x = unique(rows, rows)", "ARGUMENTS"),
        ("x = latest([])", "ARGUMENTS"),
        ("x = earliest(rows, field='absent')", "VALUE_ERROR"),
        ("x = [r for mem in rows]", "RUNTIME"),
        ("rows.append(rows)", "RUNTIME"),
        ("sum = 0", "RESERVED_NAME"),
        ("x = max(rows, key=lambda r: r['end_frame'])", "UNSUPPORTED_SYNTAX"),
    ],
)
def test_new_idioms_do_not_enable_unbounded_or_unsafe_execution(body, error, view):
    with pytest.raises(QAProtocolError, match=error):
        execute(READ + body + "\n" + RETURN, view)


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://example.com:80",
        "http://127.0.0.1:8761/evil",
        "http://127.0.0.1:8761?x=1",
        "http://user@127.0.0.1:8761",
    ],
)
def test_dev_runner_is_loopback_only(endpoint):
    from uav_codemem.benchmarks.sis_protocol_dev import LoopbackModel

    with pytest.raises(ValueError, match="endpoint"):
        LoopbackModel(endpoint)
