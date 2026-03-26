from __future__ import annotations

from collections import Counter

import src.eval.web_eval_data as web_eval_data


def test_get_question_type_samples_prefers_real_bank(monkeypatch) -> None:
    fake_bank = {
        "multiple_choice": [{"id": "mc1", "input": "q1"}],
        "binary": [{"id": "b1", "input": "q2"}],
        "reasoning_reading": [{"id": "r1", "input": "q3", "context": "ctx"}],
    }
    monkeypatch.setattr(web_eval_data, "get_real_question_type_bank", lambda: fake_bank)
    samples = web_eval_data.get_question_type_samples(limit_per_type=1)
    assert set(samples.keys()) == {"multiple_choice", "binary", "reasoning_reading"}
    assert samples["reasoning_reading"][0]["context"] == "ctx"


def test_get_rag_eval_dataset_balanced_interleave(monkeypatch) -> None:
    fake_bank = {
        "multiple_choice": [{"id": f"mc{i}", "gold_question_type": "multiple_choice"} for i in range(4)],
        "binary": [{"id": f"b{i}", "gold_question_type": "binary"} for i in range(4)],
        "reasoning_reading": [{"id": f"r{i}", "gold_question_type": "reasoning_reading"} for i in range(4)],
    }
    monkeypatch.setattr(web_eval_data, "get_real_question_type_bank", lambda: fake_bank)
    web_eval_data.get_rag_eval_dataset.cache_clear()
    rows = web_eval_data.get_rag_eval_dataset(target_per_type=2, seed=7)
    counter = Counter([row.get("gold_question_type", "") for row in rows])
    assert len(rows) == 6
    assert counter["multiple_choice"] == 2
    assert counter["binary"] == 2
    assert counter["reasoning_reading"] == 2
    assert rows[0]["gold_question_type"] == "multiple_choice"
    assert rows[1]["gold_question_type"] == "binary"
    assert rows[2]["gold_question_type"] == "reasoning_reading"

