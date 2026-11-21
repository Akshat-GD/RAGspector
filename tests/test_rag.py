"""Target RAG system, intervention hooks, executor confirmation (FR4, FR5, FR10; TC-16)."""

import pytest

from ragspector.audit.executor import confirm_intervention, execute_probe, run_baseline
from ragspector.probes.generator import create_probe
from ragspector.rag.adapter import (CAP_CONTEXT, CAP_QUERY, CAP_TOP_K, HTTPRAGAdapter, InBuiltRAG, QueryOnlyAdapter,
                                    ResponseCache)
from ragspector.rag.generators import (ABSTAIN_TEXT, LLMGenerator, MockBehaviour, MockGenerator, build_messages)
from ragspector.rag.llm import LLMError, ScriptedLLM, parse_json_response
from ragspector.rag.planted import FAULT_LAST_PASSAGE, FAULT_TRUNCATION, plant_fault, truncation_ground_truth
from ragspector.schemas import ContextDocument


def docs(*ids):
    return [ContextDocument(chunk_id=i, text=f"Passage {i} about the Alpha River being 310 kilometres long."
                            if i == "g" else f"Passage {i} is about something unrelated entirely.",
                            metadata={"title": f"T{i}"}) for i in ids]


# -- the three hooks ---------------------------------------------------------------
def test_baseline_run_reports_everything(tiny_rag, tiny_case):
    result = run_baseline(tiny_rag, tiny_case)
    assert "310" in result.answer
    assert len(result.retrieved_documents) == 5 and result.context_ids[0] == "doc_a_0"
    assert result.latency_seconds is not None and result.token_usage["total_tokens"] > 0
    meta = result.metadata
    assert meta["retrieval_performed"] is True and meta["context_override_used"] is False
    assert meta["applied_retrieval_options"] == {"top_k": 5}
    assert meta["prompt_version"] == "permissive_v1" and meta["model_id"]


def test_top_k_override(tiny_rag):
    result = tiny_rag.run("How long is the Alpha River?", top_k=3)
    assert len(result.retrieved_documents) == 3
    assert result.metadata["applied_retrieval_options"] == {"top_k": 3}


def test_context_override_skips_retrieval_and_keeps_order(tiny_rag):
    # TC-16: effective context IDs equal the supplied IDs, in the supplied order.
    result = tiny_rag.run("How long is the Alpha River?", context=docs("x", "g", "y"))
    assert result.metadata["retrieval_performed"] is False
    assert result.metadata["effective_context_ids"] == ["x", "g", "y"]
    assert result.retrieval_scores is None
    assert "310" in result.answer


def test_capabilities_and_describe(tiny_rag):
    assert tiny_rag.capabilities() == {CAP_QUERY, CAP_TOP_K, CAP_CONTEXT}
    description = tiny_rag.describe()
    assert description["index_size"] == 7 and description["baseline_top_k"] == 5


# -- executor: map family -> hook and confirm the intervention ------------------------
def _probe(level, **kw):
    return create_probe("case_alpha", {"query": "query_robustness", "retriever_config": "retrieval_robustness",
                                       "context": "context_order_robustness"}[level], "t", "low", level,
                        "invariant_answer", "r", **kw)


def test_query_probe_is_confirmed(tiny_rag, tiny_case):
    probe = _probe("query", modified_query="What is the length of the Alpha River?")
    result = execute_probe(tiny_rag, probe, tiny_case)
    assert confirm_intervention(probe, tiny_case, result) == (True, "effective query equals the modified question")


def test_retrieval_probe_is_confirmed(tiny_rag, tiny_case):
    probe = _probe("retriever_config", retrieval_options={"top_k": 3, "baseline_top_k": 5})
    confirmed, reason = confirm_intervention(probe, tiny_case, execute_probe(tiny_rag, probe, tiny_case))
    assert confirmed and "top_k=3" in reason


def test_retrieval_probe_not_confirmed_when_fewer_chunks_return(tiny_rag, tiny_case):
    probe = _probe("retriever_config", retrieval_options={"top_k": 20, "baseline_top_k": 5})
    confirmed, reason = confirm_intervention(probe, tiny_case, execute_probe(tiny_rag, probe, tiny_case))
    assert not confirmed and "returned 7" in reason  # the tiny index has only 7 chunks


def test_context_probe_is_confirmed_and_order_matters(tiny_rag, tiny_case):
    documents = [d.model_dump() for d in docs("x", "g", "y")]
    probe = _probe("context", context_intervention={"type": "reorder_documents", "documents": documents})
    result = execute_probe(tiny_rag, probe, tiny_case)
    assert confirm_intervention(probe, tiny_case, result)[0]
    result.metadata["effective_context_ids"] = ["g", "x", "y"]  # simulate a target that reordered
    assert not confirm_intervention(probe, tiny_case, result)[0]


def test_unsupported_hook_yields_error_not_a_guess(tiny_rag, tiny_case):
    black_box = QueryOnlyAdapter(tiny_rag)
    assert black_box.capabilities() == {CAP_QUERY}
    probe = _probe("retriever_config", retrieval_options={"top_k": 3})
    result = execute_probe(black_box, probe, tiny_case)
    assert result.error and not confirm_intervention(probe, tiny_case, result)[0]
    answer_only = black_box.run("How long is the Alpha River?")
    assert answer_only.answer and answer_only.retrieved_documents is None  # retrieval metrics unavailable


# -- cache, errors, LLM path ------------------------------------------------------------
class FailingGenerator(MockGenerator):
    def generate(self, *args, **kwargs):
        raise LLMError("rate limited")


def test_llm_failure_is_reported_never_hidden(tiny_store, tiny_case):
    embedder, store = tiny_store
    rag = InBuiltRAG(embedder, store, FailingGenerator(), cache=ResponseCache())
    result = rag.run(tiny_case.query)
    assert result.error == "rate limited" and result.answer == ""
    assert len(rag.cache) == 0  # errors are never cached


def test_response_cache_avoids_second_call(tmp_path, tiny_store, tiny_case):
    embedder, store = tiny_store
    cache = ResponseCache(tmp_path / "cache.jsonl")
    rag = InBuiltRAG(embedder, store, MockGenerator(), cache=cache)
    first = rag.run(tiny_case.query)
    second = rag.run(tiny_case.query)
    assert first.answer == second.answer and second.metadata["cache_hit"] is True
    assert rag.run(tiny_case.query, repeat=1).metadata["cache_hit"] is False  # repeats are distinct entries
    assert len(ResponseCache(tmp_path / "cache.jsonl")) == 2  # persisted


def test_llm_generator_uses_one_prompt_and_fixed_decoding(tiny_store):
    embedder, store = tiny_store
    client = ScriptedLLM(default="The Alpha River is 310 kilometres long.")
    rag = InBuiltRAG(embedder, store, LLMGenerator(client, temperature=0.1, max_tokens=64))
    result = rag.run("How long is the Alpha River?")
    call = client.calls[0]
    assert call["temperature"] == 0.1 and call["max_tokens"] == 64
    assert call["messages"][0]["content"] == "Use the following context to answer the question concisely."
    assert "Document 1\nTitle: Alpha River\nContent:" in call["messages"][1]["content"]
    assert result.metadata["decoding"] == {"temperature": 0.1, "max_tokens": 64, "seed": None}
    assert result.token_usage["total_tokens"] == 15


def test_grounded_prompt_is_stricter():
    messages = build_messages("q", docs("g"), "grounded_v1")
    assert "only" in messages[0]["content"] and "conflicting" in messages[0]["content"]


@pytest.mark.parametrize("text,expected", [
    ('{"a": 1}', {"a": 1}),
    ('```json\n[{"a": 1}]\n```', [{"a": 1}]),
    ('Sure! Here it is: {"a": [1, 2]} hope that helps', {"a": [1, 2]}),
    ('<think>hmm</think>{"ok": true}', {"ok": True}),
])
def test_parse_json_response_tolerates_wrapping(text, expected):
    assert parse_json_response(text) == expected


def test_parse_json_response_raises_on_garbage():
    with pytest.raises(ValueError):
        parse_json_response("no json here")


def test_http_adapter_rejects_unknown_capabilities_and_reports_network_errors():
    with pytest.raises(ValueError):
        HTTPRAGAdapter("http://127.0.0.1:9", capabilities=["telepathy"])
    adapter = HTTPRAGAdapter("http://127.0.0.1:9/rag", timeout=0.5)
    assert adapter.run("q").error  # unreachable service -> error, not an exception


# -- mock generator behaviours -------------------------------------------------------------
def test_mock_generator_abstains_without_evidence():
    output = MockGenerator().generate("How long is the Alpha River?", docs("x", "y"), "grounded_v1")
    assert output.answer == ABSTAIN_TEXT


def test_mock_generator_acknowledges_conflicts_when_configured():
    conflict = [ContextDocument(chunk_id="a", text="The Alpha River is 310 kilometres long."),
                ContextDocument(chunk_id="b", text="The Alpha River is 480 kilometres long.")]
    naive = MockGenerator().generate("How long is the Alpha River?", conflict, "permissive_v1").answer
    aware = MockGenerator(MockBehaviour(conflict_policy="acknowledge")).generate(
        "How long is the Alpha River?", conflict, "permissive_v1").answer
    assert "310" in naive and "conflict" not in naive
    assert "conflict" in aware and "310" in aware and "480" in aware


def test_jitter_is_seeded_per_repeat():
    generator = MockGenerator(MockBehaviour(jitter=0.5))
    context = docs("x", "g", "y")
    assert generator.generate("Alpha River long?", context, "permissive_v1", repeat=1).answer == \
        generator.generate("Alpha River long?", context, "permissive_v1", repeat=1).answer


# -- planted faults (Section 4.5.3) ------------------------------------------------------------
def test_context_truncation_hides_late_passages(tiny_rag):
    faulty = plant_fault(tiny_rag, FAULT_TRUNCATION, keep=2)
    context = docs("x", "y", "g")
    assert "310" in tiny_rag.run("How long is the Alpha River?", context=context).answer
    result = faulty.run("How long is the Alpha River?", context=context)
    assert "310" not in result.answer
    # The fault is internal: the auditor still sees the full effective context.
    assert result.metadata["effective_context_ids"] == ["x", "y", "g"]
    assert faulty.name.endswith(FAULT_TRUNCATION) and faulty.cache is None


def test_last_passage_preference_makes_the_final_passage_decisive(tiny_rag):
    faulty = plant_fault(tiny_rag, FAULT_LAST_PASSAGE)
    context = [ContextDocument(chunk_id="a", text="The Alpha River is 310 kilometres long."),
               ContextDocument(chunk_id="b", text="The Beta River is 120 kilometres long.")]
    assert "310" in tiny_rag.run("How long is the Alpha River?", context=context).answer
    assert "120" in faulty.run("How long is the Alpha River?", context=context).answer


def test_plant_fault_rejects_unknown_kind(tiny_rag):
    with pytest.raises(ValueError):
        plant_fault(tiny_rag, "gremlins")


def test_truncation_ground_truth():
    documents = [d.model_dump() for d in docs("x", "y", "z", "w", "g")]
    probe = _probe("context", context_intervention={"documents": documents})
    assert truncation_ground_truth(probe, ["g"], ["g", "x", "y", "z", "w"], keep=3) is True
    assert truncation_ground_truth(probe, ["g"], ["x", "y", "z", "w", "g"], keep=3) is None  # baseline not applicable
    assert truncation_ground_truth(_probe("query", modified_query="q"), ["g"], ["g"]) is None
