import json

import pytest

from uav_codemem.benchmarks.sis_data import public_question, safe_relative, stratified_sample
from uav_codemem.benchmarks.sis_qa import QACodeRuntime, episodic_view, extract_answer, score_predictions
from uav_codemem.code_runtime import ProgramError
from uav_codemem.store import EventStore


@pytest.mark.parametrize(
    "text,expected",
    [
        ("A", "A"),
        ("(C)", "C"),
        ("Answer: B", "B"),
        ("答案是D", "D"),
        ("A drone turns right", None),
        ("<think>Answer: C", None),
        ("<think>maybe A</think>\nD", "D"),
        ("", None),
    ],
)
def test_answer_parser(text, expected):
    assert extract_answer(text) == expected


def sample_rows():
    return [
        {
            "question_id": f"{task}_{i}",
            "task_type": task,
            "video_name": "a.mp4",
            "question": "q",
            "options": {"A": "one", "B": "two"},
            "answer": "A",
            "secret_gold": "hidden",
        }
        for task in ["action_recall", "object_existence"]
        for i in range(5)
    ]


def test_selection_is_order_independent_and_stratified():
    rows = sample_rows()
    assert stratified_sample(rows, 2) == stratified_sample(list(reversed(rows)), 2)
    assert len(stratified_sample(rows, 2)) == 4
    with pytest.raises(ValueError):
        stratified_sample(rows + [rows[0]])


def test_gold_never_enters_public_question():
    prompt = json.dumps(public_question(sample_rows()[0]))
    assert "answer" not in prompt and "secret_gold" not in prompt and "hidden" not in prompt


@pytest.mark.parametrize("path", ["/etc/passwd", "../video.mp4", "video/../../x", "video\\x"])
def test_dataset_path_traversal(path):
    with pytest.raises(ValueError):
        safe_relative(path)


def test_video_memory_and_code_are_nonmetric_and_bounded(tmp_path):
    store = EventStore(tmp_path / "events.sqlite")
    records = [{"record_id": "w0", "end_frame": 7, "summary": "bridge", "action": "turn left"}]
    view = episodic_view(store, "video1", records)
    assert not view.find()
    assert view.history()[0]["metric_geometry"] is False
    runtime = QACodeRuntime(["w0"])
    result = runtime.run(
        'rows = mem.history(kind="task", limit=100)\nReturnAnswer("A", [rows[0]["record_id"]])', view
    )
    assert result["decision"]["answer"] == "A"
    assert result["memory_reads"] == 1
    for code in [
        'import os\nReturnAnswer("A", ["w0"])',
        'ReturnAnswer("A", ["w0"])',
        'rows = mem.history()\nReturnAnswer("A", ["invented"])',
        'rows = mem.find()\nReturnAnswer("A", ["w0"])',
        'rows = mem.history()\nReturnDecision({"kind":"hold"})',
        'ReturnAnswer = "A"',
    ]:
        with pytest.raises(ProgramError):
            QACodeRuntime(["w0"]).run(code, view)
    store.close()


def test_failed_predictions_do_not_shrink_denominator():
    rows = stratified_sample(sample_rows(), 2)
    preds = [{"mode": "video_full", "question_id": rows[0]["question_id"], "answer": "A"}]
    report = score_predictions(rows, preds)
    assert report["scores"]["video_full"]["total"] == 4
    assert report["scores"]["video_full"]["invalid_or_missing"] == 3
