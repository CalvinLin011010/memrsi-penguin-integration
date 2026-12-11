import json

from memory_benchmark.report import _api_records


def test_api_record_collection_finds_factory_training_steps_at_run_root(tmp_path):
    training_steps = tmp_path / "factory-grpo-256r1" / "training_steps.jsonl"
    training_steps.parent.mkdir(parents=True)
    record = {
        "purpose": "memfactory-train:conv-26-q0012:group1:candidate0",
        "usage": {"prompt_tokens": 120, "completion_tokens": 8},
    }
    training_steps.write_text(
        json.dumps({"api_records": [record]}) + "\n", encoding="utf-8"
    )

    assert _api_records(tmp_path, []) == [record]


def test_api_record_collection_deduplicates_cached_request_ids(tmp_path):
    training_steps = tmp_path / "factory-grpo-256r1" / "training_steps.jsonl"
    training_steps.parent.mkdir(parents=True)
    original = {
        "purpose": "memfactory-train:case:group1:candidate0",
        "request_id": "request-1",
        "charge_upper_cny": 0.001,
    }
    cached = {**original, "cached": True}
    training_steps.write_text(
        json.dumps({"api_records": [original, cached]}) + "\n", encoding="utf-8"
    )

    assert _api_records(tmp_path, []) == [original]
