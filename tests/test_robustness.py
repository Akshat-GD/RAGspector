"""Failure modes of a long real-model run, fixed before the run.

Every test here reproduces something that would otherwise have gone wrong hours
into the Wikipedia experiment: provider errors, reasoning-model replies,
interrupted writes, rate limits, resumption, offline analysis, Excel-edited
review files and mixed-up artefact directories.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ragspector.audit.outcome_table import ServiceFailure, record_retryable
from ragspector.benchmark import builder as bench
from ragspector.config import Settings
from ragspector.evaluation.judge import LLMJudge
from ragspector.io import append_jsonl, iter_jsonl, read_jsonl, write_json, write_jsonl
from ragspector.pipeline import Pipeline
from ragspector.probes import fixtures as fixture_tools
from ragspector.probes.review import ReviewLog, import_review_csv
from ragspector.rag import llm as llm_module
from ragspector.rag.generators import GenerationOutput
from ragspector.rag.llm import LLMError, LLMQuotaError, OpenAICompatibleClient, ScriptedLLM, strip_reasoning
from ragspector.schemas import BenchmarkCase, GoldEvidence, KeyFact

from conftest import small_settings


# --------------------------------------------------------------------------- #
# A scripted OpenAI-compatible HTTP server
# --------------------------------------------------------------------------- #
class _Server:
    """Replies with a queue of (status, body, headers) tuples; "DROP" closes the
    connection without a response. Records every request payload."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests: list[dict] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                server.requests.append(payload)
                reply = server.replies.pop(0) if server.replies else (200, _ok("default"), {})
                if reply == "DROP":
                    self.close_connection = True
                    self.connection.shutdown(2)
                    return
                status, body, headers = reply
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for key, value in headers.items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def _ok(text, finish="stop"):
    return {"model": "m", "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            "choices": [{"message": {"content": text}, "finish_reason": finish}]}


@pytest.fixture
def no_sleep(monkeypatch):
    slept = []
    monkeypatch.setattr(llm_module.time, "sleep", lambda seconds: slept.append(seconds))
    return slept


def _client(server, **kwargs):
    return OpenAICompatibleClient(server.url, "test-model", api_key="k", timeout=5, **kwargs)


def test_reasoning_block_is_stripped_and_finish_reason_recorded(no_sleep):
    server = _Server([(200, _ok("<think>long reasoning</think>\nParis is the capital."), {})])
    try:
        reply = _client(server).complete([{"role": "user", "content": "q"}])
    finally:
        server.close()
    assert reply.text == "Paris is the capital."
    assert reply.finish_reason == "stop"


def test_empty_completion_is_an_error_not_an_empty_answer(no_sleep):
    # A reasoning model that spent max_tokens thinking returns no answer.
    server = _Server([(200, _ok("<think>unfinished", finish="length"), {})] * 3)
    try:
        with pytest.raises(LLMError, match="empty completion.*max_tokens"):
            _client(server, max_retries=2).complete([{"role": "user", "content": "q"}])
    finally:
        server.close()
    assert len(server.requests) == 3


def test_rate_limit_honours_retry_after_and_dropped_connection_is_retried(no_sleep):
    server = _Server([(429, {"error": {"message": "Rate limit exceeded: free-models-per-min."}}, {"Retry-After": "7"}),
                      "DROP",
                      (500, {"error": {"message": "boom"}}, {}),
                      (200, _ok("fine"), {})])
    try:
        reply = _client(server).complete([{"role": "user", "content": "q"}])
    finally:
        server.close()
    assert reply.text == "fine"
    assert no_sleep[0] == 7.0            # Retry-After wins over the 2 s back-off
    assert len(server.requests) == 4


def test_daily_quota_stops_at_once(no_sleep):
    server = _Server([(429, {"error": {"message": "Rate limit exceeded: free-models-per-day. Add 10 credits"}}, {})])
    try:
        with pytest.raises(LLMQuotaError):
            _client(server).complete([{"role": "user", "content": "q"}])
    finally:
        server.close()
    assert len(server.requests) == 1 and not no_sleep


def test_bad_credentials_fail_fast(no_sleep):
    server = _Server([(401, {"error": {"message": "No auth credentials found"}}, {})])
    try:
        with pytest.raises(LLMError, match="credentials"):
            _client(server).complete([{"role": "user", "content": "q"}])
    finally:
        server.close()
    assert len(server.requests) == 1


def test_json_mode_rejected_by_provider_is_retried_without_it(no_sleep):
    server = _Server([(400, {"error": {"message": "response_format is not supported"}}, {}),
                      (200, _ok('{"a": 1}'), {}), (200, _ok('{"b": 2}'), {})])
    client = _client(server)
    try:
        assert client.complete([{"role": "user", "content": "q"}], json_mode=True).text == '{"a": 1}'
        client.complete([{"role": "user", "content": "q"}], json_mode=True)
    finally:
        server.close()
    assert "response_format" in server.requests[0]
    assert "response_format" not in server.requests[1]
    assert "response_format" not in server.requests[2]   # remembered for the client
    assert client.json_mode_supported is False


def test_extra_body_and_qwen3_no_think_switch(no_sleep):
    server = _Server([(200, _ok("ok"), {}), (200, _ok("ok"), {})])
    try:
        OpenAICompatibleClient(server.url, "qwen3:8b", timeout=5, disable_thinking=True,
                               extra_body={"reasoning": {"effort": "low"}}).complete(
            [{"role": "system", "content": "s"}, {"role": "user", "content": "question"}])
        OpenAICompatibleClient(server.url, "llama3", timeout=5, disable_thinking=True).complete(
            [{"role": "user", "content": "question"}])
    finally:
        server.close()
    first, second = server.requests
    assert first["reasoning"] == {"effort": "low"}
    assert first["messages"][-1]["content"].endswith("/no_think")
    assert first["messages"][0]["content"] == "s"
    assert second["messages"][-1]["content"] == "question"    # only Qwen3 gets the switch


def test_from_env_validates_configuration(monkeypatch):
    monkeypatch.setenv("TESTPFX_BASE_URL", "openrouter.ai/api/v1")
    monkeypatch.setenv("TESTPFX_MODEL", "m")
    with pytest.raises(LLMError, match="http"):
        OpenAICompatibleClient.from_env("TESTPFX")
    monkeypatch.setenv("TESTPFX_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.delenv("TESTPFX_API_KEY", raising=False)
    with pytest.raises(LLMError, match="API_KEY"):
        OpenAICompatibleClient.from_env("TESTPFX")


def test_strip_reasoning_handles_unclosed_block():
    assert strip_reasoning("<think>a</think> answer") == "answer"
    assert strip_reasoning("answer <think>cut off") == "answer"
    assert strip_reasoning("<think>never finished") == ""


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def test_truncated_last_line_is_skipped_but_corruption_is_not(tmp_path):
    path = tmp_path / "log.jsonl"
    append_jsonl({"a": 1}, path)
    append_jsonl({"a": 2}, path)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write('{"a": 3, "b": "cut')          # the process died mid-append
    with pytest.warns(RuntimeWarning, match="truncated last line"):
        assert [r["a"] for r in iter_jsonl(path)] == [1, 2]
    path.write_text('{"a": 1}\nGARBAGE\n{"a": 2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        list(iter_jsonl(path))


def test_atomic_writes_leave_no_temporary_files(tmp_path):
    write_json({"x": 1}, tmp_path / "a.json")
    write_jsonl([{"x": 1}], tmp_path / "b.jsonl.gz")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json", "b.jsonl.gz"]
    assert read_jsonl(tmp_path / "b.jsonl.gz") == [{"x": 1}]


# --------------------------------------------------------------------------- #
# Resumption and the circuit breaker
# --------------------------------------------------------------------------- #
class _Flaky:
    """Wraps a generator; fails while ``broken`` is set."""

    def __init__(self, inner):
        self.inner, self.broken, self.model_id = inner, True, inner.model_id

    def decoding_settings(self):
        return self.inner.decoding_settings()

    def generate(self, query, documents, prompt_version, repeat=0) -> GenerationOutput:
        if self.broken:
            raise LLMError("HTTP 503: service unavailable")
        return self.inner.generate(query, documents, prompt_version, repeat=repeat)


def test_baselines_stop_on_repeated_failure_and_resume(tmp_path):
    pipe = Pipeline(small_settings(str(tmp_path)), log=None)
    cases = pipe.build_benchmark()
    flaky = _Flaky(pipe.rag.generator)
    pipe.rag.generator = flaky
    with pytest.raises(ServiceFailure, match="5 consecutive cases"):
        pipe.run_baselines(cases)
    saved = read_jsonl(pipe.paths["baselines"])
    assert len(saved) == 5                                  # finished (failed) cases were checkpointed

    flaky.broken = False
    pipe._baselines = None
    records = pipe.run_baselines(cases)                     # resumes, retrying the failed cases
    assert set(records) == {c.case_id for c in cases}
    assert not any(r.error for record in records.values() for r in record.results)
    assert len(read_jsonl(pipe.paths["baselines"])) == len(cases)   # rewritten clean at the end


def test_outcome_table_retries_failed_records_on_resume(tmp_path):
    pipe = Pipeline(small_settings(str(tmp_path)), log=None)
    cases = pipe.build_benchmark()
    pipe.run_baselines(cases)
    pipe.build_probes()
    flaky = _Flaky(pipe.rag.generator)
    pipe.rag.generator = flaky
    with pytest.raises(ServiceFailure, match="5 consecutive probes"):
        pipe.build_outcome_table()
    flaky.broken = False
    pipe._table = None
    table = pipe.build_outcome_table()
    assert table and not any(record_retryable(r) for r in table.values())
    assert all(r.n_runs == pipe.settings.audit.repeats for r in table.values())


def test_quota_error_propagates_instead_of_becoming_indeterminate(tmp_path):
    pipe = Pipeline(small_settings(str(tmp_path)), log=None)
    cases = pipe.build_benchmark()

    class Quota(_Flaky):
        def generate(self, *args, **kwargs):
            raise LLMQuotaError("free-models-per-day")

    pipe.rag.generator = Quota(pipe.rag.generator)
    with pytest.raises(LLMQuotaError):
        pipe.run_baselines(cases)


# --------------------------------------------------------------------------- #
# Offline analysis and artefact-directory safety
# --------------------------------------------------------------------------- #
def test_card_rebuilds_from_saved_artefacts_without_target_or_key(tmp_path, monkeypatch):
    settings = small_settings(str(tmp_path))
    Pipeline(settings, log=None).run_all(force=True, compare=False)
    offline = settings.model_copy(deep=True)
    offline.target.generator = "llm"          # building the target would now need an API key
    monkeypatch.delenv("RAGSPECTOR_TARGET_BASE_URL", raising=False)
    pipe = Pipeline(offline, log=None)
    card = pipe.build_card()
    assert card.target["model_id"] == "deterministic-mock-extractive"
    assert pipe._rag is None and pipe._target_client is None


def test_directory_of_another_experiment_is_refused(tmp_path):
    Pipeline(small_settings(str(tmp_path)), log=None).build_kb()
    other = small_settings(str(tmp_path))
    other.kb.chunk_size = 1500
    with pytest.raises(RuntimeError, match="different configuration"):
        Pipeline(other, log=None)


def test_empty_benchmark_is_not_saved(tmp_path):
    articles = tmp_path / "articles.jsonl"
    write_jsonl([{"id": str(i), "title": f"Topic {i}", "url": "",
                  "text": f"Topic {i} was founded in 19{i:02d} by settlers. " * 20} for i in range(6)], articles)
    settings = Settings(name="t", data_dir=str(tmp_path / "run"))
    settings.kb.source, settings.kb.articles_path = "jsonl", str(articles)
    settings.kb.chunk_size, settings.kb.chunk_overlap = 400, 50
    settings.target.generator = "llm"
    settings.benchmark.n_cases, settings.benchmark.sample_articles = 4, 6
    pipe = Pipeline(settings, log=None, judge_client=ScriptedLLM(default="this is not JSON"))
    with pytest.raises(RuntimeError, match="No benchmark case was accepted"):
        pipe.build_benchmark()
    assert not pipe.paths["benchmark"].exists()
    assert pipe.paths["rejections"].exists()


def test_preflight_reports_an_unusable_model(tmp_path):
    settings = small_settings(str(tmp_path))
    settings.target.generator = "llm"
    pipe = Pipeline(settings, log=None, target_client=ScriptedLLM(responses=["__ERROR__"]))
    report = pipe.check_llm(["target"])
    assert report["target"]["ok"] is False
    with pytest.raises(RuntimeError, match="preflight"):
        Pipeline(settings, log=None, target_client=ScriptedLLM(responses=["__ERROR__"])).require_llm(["target"])


# --------------------------------------------------------------------------- #
# Model output and human input in the wild
# --------------------------------------------------------------------------- #
PASSAGE = {"source_id": "doc_1_0", "title": "Avalon",
           "text": "Avalon was founded in 1919 by 19 settlers from the coast. It has a harbour."}


def test_benchmark_accepts_capitalised_fields_and_rejects_a_second_question_per_passage():
    base = {"source_id": "doc_1_0", "status": "OK", "answer": "1919",
            "evidence_quote": "Avalon was founded in 1919 by 19 settlers from the coast.",
            "key_facts": [{"fact": "1919"}], "task_type": "Factual", "difficulty": "Easy"}
    first = {**base, "question": "In which year was Avalon founded?"}
    second = {**base, "question": "When did settlers found Avalon?"}
    cases, rejections = bench.build_cases([first, second], [PASSAGE], generator_model="m")
    assert len(cases) == 1 and cases[0].task_type == "factual"
    assert cases[0].key_facts[0].text == "1919" and cases[0].key_facts[0].match == "span"
    assert rejections[0]["errors"] == ["duplicate_source_passage"]


def test_answer_leakage_uses_word_boundaries():
    candidate = {"source_id": "doc_1_0", "status": "ok", "question": "How many settlers founded Avalon in 1919?",
                 "answer": "19", "evidence_quote": "Avalon was founded in 1919 by 19 settlers from the coast.",
                 "task_type": "factual", "difficulty": "easy"}
    assert "possible_answer_leakage" not in bench.validate_candidate(candidate, {"doc_1_0": PASSAGE}, set())


def test_conflict_fixture_alters_only_the_standalone_number():
    case = BenchmarkCase(case_id="c1", query="How many settlers founded Avalon?", reference_answer="19",
                         gold_evidence=[GoldEvidence(document_id="doc_1_0", title="Avalon", text=PASSAGE["text"],
                                                     supporting_quote=PASSAGE["text"].split(" It has")[0])],
                         gold_evidence_ids=["doc_1_0"], key_facts=[KeyFact(text="19")])
    fixture = fixture_tools.draft_numeric_fixture(case, auto_verify=True)
    assert fixture["original_value"] == "19"
    assert "1919" in fixture["contradictory_text"]                      # the year is untouched
    assert f"by {fixture['conflict_value']} settlers" in fixture["contradictory_text"]


def test_review_csv_saved_by_excel_is_imported(tmp_path):
    path = tmp_path / "review_queue.csv"
    text = ("probe_id;family;decision;reviewer;reason\r\n"
            "probe_a;noise_robustness;Approve;Ravi;caf\xe9 is fine\r\n"
            "probe_b;noise_robustness;rejected;;contains the answer\r\n"
            "probe_c;noise_robustness;;;\r\n")
    path.write_bytes(text.encode("cp1252"))
    log = ReviewLog(tmp_path / "log.jsonl")
    assert import_review_csv(path, log) == 2
    latest = log.latest()
    assert latest["probe_a"].decision == "approve" and latest["probe_a"].reason == "caf\xe9 is fine"
    assert latest["probe_b"].decision == "reject" and latest["probe_b"].reviewer == "reviewer-1"


def test_llm_judge_tolerates_harmless_schema_variants():
    reply = json.dumps({"claims": [{"claim": "Avalon was founded in 1919.", "label": "Supported",
                                    "supporting": None, "contradicting": ["passage 2"]}],
                        "facts": [{"stated_in_answer": True, "supported_by_context": True}],
                        "abstained": None, "acknowledges_conflict": False})
    judge = LLMJudge(ScriptedLLM([reply]))
    report = judge.assess("q", "Avalon was founded in 1919.", ["p1", "p2"], ["1919"])
    assert report is not None and report.claims[0].label == "supported"
    assert report.claims[0].supporting == [] and report.claims[0].contradicting == [1]


def test_llm_judge_stops_on_quota():
    class QuotaLLM(ScriptedLLM):
        def complete(self, *args, **kwargs):
            raise LLMQuotaError("per-day")

    with pytest.raises(LLMQuotaError):
        LLMJudge(QuotaLLM()).assess("q", "a", ["p"], [])
