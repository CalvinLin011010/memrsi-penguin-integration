import json
from types import SimpleNamespace

from memory_benchmark import run


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_evaluation_contexts_use_factory_inference_config_output_dirs(tmp_path, monkeypatch):
    case = {
        "case_id": "conv-41-q0001",
        "conversation_id": "conv-41",
        "question": "When did the event happen?",
        "category": 5,
        "split": "test",
    }
    _write_jsonl(tmp_path / "public-test.jsonl", [case])
    _write_jsonl(
        tmp_path / "rag-contexts.jsonl",
        [{**case, "context": "event evidence", "retrieved_records": [], "retrieval_audit": {}}],
    )
    _write_jsonl(tmp_path / "factory-test-public.jsonl", [{"case_id": case["case_id"]}])
    (tmp_path / "protocol-lock.json").write_text("{}", encoding="utf-8")
    (tmp_path / "memrl").mkdir()
    (tmp_path / "memrl/frozen-bank.json").write_text("[]", encoding="utf-8")
    (tmp_path / "memrsi").mkdir()
    (tmp_path / "memrsi/conv-41-bank.json").write_text("[]", encoding="utf-8")

    configured_dirs = {
        "memfactory_base": tmp_path / "memfactory_base_256r1",
        "memfactory_grpo": tmp_path / "memfactory_grpo_256r1",
    }
    config_names = {
        "memfactory_base": "factory-base-256r1-infer-config.json",
        "memfactory_grpo": "factory-trained-256r1-infer-config.json",
    }
    for method, output_dir in configured_dirs.items():
        (tmp_path / config_names[method]).write_text(
            json.dumps({"output_dir": str(output_dir)}), encoding="utf-8"
        )
        _write_jsonl(
            output_dir / "memories.jsonl",
            [{"case_id": case["case_id"], "memory": f"{method} memory"}],
        )

    class FakeIndex:
        def __init__(self, records, embedder):
            pass

        def context_details(self, question):
            return {
                "context": "MemRSI evidence",
                "candidate_records": [],
                "candidate_ids": [],
                "kept_ids": [],
                "dropped_ids": [],
                "context_bytes": len("MemRSI evidence"),
            }

    monkeypatch.setattr(run, "Embedder", lambda _: object())
    monkeypatch.setattr(run, "Index", FakeIndex)
    retrieval_queries = []
    monkeypatch.setattr(
        run,
        "retrieve_procedures_for_query",
        lambda records, query, embedder: retrieval_queries.append(query) or [],
        raising=False,
    )

    contexts = run.evaluation_contexts(SimpleNamespace(output=tmp_path))

    assert len(contexts) == 5
    assert {row["method"] for row in contexts} == set(run.METHODS)
    assert retrieval_queries == [case["question"]]
