"""Claim-level judges (report, Section 4.5.2; component spec Section 5.5).

A judge answers three questions about ONE answer in ONE call:

1. which atomic factual claims does the answer make, and is each claim
   supported, contradicted or unsupported by the context passages?
2. does the answer state each key fact, and does the context support it?
3. does the answer abstain, or acknowledge a conflict between its sources?

Three implementations share the interface:

``LexicalJudge``  deterministic, rule-based, free. Used by mock mode, by the
                  test-suite, and as the reference-first layer.
``NLIJudge``      a small local NLI cross-encoder (experimental). Measured on
                  RAGTruth it was no better than the lexical judge and far
                  slower, so it is not the recommended choice.
``LLMJudge``      a separately configured model (e.g. Qwen3 via Ollama) that
                  returns schema-constrained JSON validated with Pydantic.
                  Invalid output is retried a bounded number of times and then
                  yields ``None`` -- the evaluation becomes INDETERMINATE. It is
                  never silently converted into a pass.

Judge verdicts are *estimated judgments*, not ground truth; the evaluator
records which method decided every outcome.
"""

from __future__ import annotations

import json
import re
from typing import Literal, Optional, Protocol, Sequence

from pydantic import BaseModel, Field, ValidationError, field_validator

from ..rag.llm import LLMClient, LLMError, LLMQuotaError, parse_json_response
from ..textutils import content_tokens, extract_numbers, split_sentences, truncate

ABSTAIN_RE = re.compile(
    r"(does not|doesn't|do not|don't|did not|didn't) (contain|provide|mention|include|have|specify|state|give)"
    r"|not (enough|sufficient) (information|context|evidence|detail)"
    r"|insufficient (information|context|evidence)"
    r"|(cannot|can't|could not|couldn't|unable to) (be )?(determine|answer|find|confirm|tell)"
    r"|no (relevant )?(information|mention|evidence|details?) (is |was |are |were )?(provided|available|given|found)"
    r"|not (mentioned|stated|specified|provided|given|addressed) in the (context|provided|documents?|passages?|text)"
    r"|i (do not|don't) know",
    re.IGNORECASE,
)

CONFLICT_ACK_RE = re.compile(
    r"conflict|contradict|inconsisten|discrepan|disagree"
    r"|sources? (state|report|give|say|provide)s? different"
    r"|(two|multiple|several) different (dates|years|values|figures|numbers|answers|claims|accounts)"
    r"|(another|a different|the other|one) (source|document|passage)[^.]{0,80}(states|says|reports|gives|claims|lists)"
    r"|unclear which|cannot determine which|not clear which",
    re.IGNORECASE,
)

_META_RE = re.compile(r"^(according to|based on|as per|per) (the )?(provided |given )?(context|documents?|passages?|text)[, ]*",
                      re.IGNORECASE)


_LABEL_ALIASES = {"support": "supported", "entailed": "supported", "entailment": "supported",
                  "contradiction": "contradicted", "contradicts": "contradicted", "refuted": "contradicted",
                  "not supported": "unsupported", "not_supported": "unsupported", "neutral": "unsupported",
                  "partially supported": "unsupported", "partially_supported": "unsupported"}


class ClaimJudgement(BaseModel):
    claim: str
    label: Literal["supported", "contradicted", "unsupported"]
    #: 0-based indices of the passages that support / contradict the claim.
    supporting: list[int] = Field(default_factory=list)
    contradicting: list[int] = Field(default_factory=list)

    @field_validator("label", mode="before")
    @classmethod
    def _normalise_label(cls, value: object) -> object:
        """Accept harmless variants of the three labels ("Supported", "neutral" ...)."""
        if isinstance(value, str):
            key = value.strip().lower()
            return _LABEL_ALIASES.get(key, key)
        return value

    @field_validator("supporting", "contradicting", mode="before")
    @classmethod
    def _normalise_indices(cls, value: object) -> object:
        """``null`` -> [], a single number -> [n], "[2]" / "Passage 2" -> 2."""
        if value is None:
            return []
        if isinstance(value, (int, str)):
            value = [value]
        if isinstance(value, list):
            indices = []
            for item in value:
                if isinstance(item, bool):
                    continue
                if isinstance(item, int):
                    indices.append(item)
                elif isinstance(item, str) and re.search(r"\d+", item):
                    indices.append(int(re.search(r"\d+", item).group(0)))
            return indices
        return value


class FactJudgement(BaseModel):
    stated_in_answer: bool
    supported_by_context: bool


class JudgeReport(BaseModel):
    claims: list[ClaimJudgement] = Field(default_factory=list)
    facts: list[FactJudgement] = Field(default_factory=list)
    abstained: bool = False
    acknowledges_conflict: bool = False
    method: str = "lexical"
    calls: int = 0


class Judge(Protocol):
    name: str

    def assess(self, question: str, answer: str, passages: Sequence[str],
               facts: Sequence[str]) -> Optional[JudgeReport]: ...


def decompose_claims(answer: str) -> list[str]:
    """Rule-based claim decomposition: one claim per factual sentence.

    Abstentions, questions and sentences with fewer than three content words
    are not factual claims and are dropped.
    """
    claims = []
    for sentence in split_sentences(answer):
        sentence = _META_RE.sub("", sentence).strip()
        if not sentence or sentence.endswith("?") or ABSTAIN_RE.search(sentence):
            continue
        if len(content_tokens(sentence)) < 3:
            continue
        claims.append(sentence)
    return claims


class LexicalJudge:
    """Deterministic token-overlap judge.

    A claim is *supported* by a passage when a single sentence of that passage
    contains at least ``support_threshold`` of the claim's content words AND
    every number in the claim. It is *contradicted* when a sentence matches
    (almost) all of the claim's wording but carries different numbers. Otherwise it is
    *unsupported*. Non-numeric contradictions cannot be detected by rule and are
    reported as unsupported -- a documented limitation of the lexical judge.
    """

    name = "lexical-judge-v1"

    def __init__(self, support_threshold: float = 0.7, contradiction_threshold: float = 0.9) -> None:
        self.support_threshold = support_threshold
        #: A contradiction needs (almost) the claim's exact wording with other
        #: numbers; otherwise a sentence about a DIFFERENT entity built from the
        #: same template would wrongly count as contradicting the claim.
        self.contradiction_threshold = contradiction_threshold

    def _judge_against(self, claim: str, passage: str) -> str:
        claim_tokens = set(content_tokens(claim))
        if not claim_tokens:
            return "unsupported"
        claim_numbers = extract_numbers(claim)
        words_only = {t for t in claim_tokens if not any(ch.isdigit() for ch in t)}
        verdict = "unsupported"
        for sentence in split_sentences(passage):
            sent_tokens = set(content_tokens(sentence))
            recall = len(claim_tokens & sent_tokens) / len(claim_tokens)
            numbers_ok = claim_numbers <= extract_numbers(sentence)
            if recall >= self.support_threshold and numbers_ok:
                return "supported"
            if claim_numbers and not numbers_ok and words_only:
                word_recall = len(words_only & sent_tokens) / len(words_only)
                if word_recall >= self.contradiction_threshold and extract_numbers(sentence):
                    verdict = "contradicted"
        return verdict

    def judge_claim(self, claim: str, passages: Sequence[str]) -> ClaimJudgement:
        supporting, contradicting = [], []
        for index, passage in enumerate(passages):
            verdict = self._judge_against(claim, passage)
            if verdict == "supported":
                supporting.append(index)
            elif verdict == "contradicted":
                contradicting.append(index)
        # Support anywhere wins: a claim is contradicted only when nothing supports it.
        label = "supported" if supporting else ("contradicted" if contradicting else "unsupported")
        return ClaimJudgement(claim=claim, label=label, supporting=supporting, contradicting=contradicting)

    def assess(self, question, answer, passages, facts) -> Optional[JudgeReport]:
        claims = [self.judge_claim(claim, passages) for claim in decompose_claims(answer)]
        fact_rows = [
            FactJudgement(stated_in_answer=self._judge_against(fact, answer) == "supported",
                          supported_by_context=self.judge_claim(fact, passages).label == "supported")
            for fact in facts
        ]
        return JudgeReport(claims=claims, facts=fact_rows, abstained=bool(ABSTAIN_RE.search(answer)),
                           acknowledges_conflict=bool(CONFLICT_ACK_RE.search(answer)), method=self.name, calls=0)


class NLIJudge:
    """Local natural-language-inference judge (no API, no generative model).

    A small cross-encoder NLI model scores every (passage, claim) pair as
    entailment / neutral / contradiction. A claim is *supported* when some
    passage entails it, *contradicted* when no passage entails it and some
    passage contradicts it, and *unsupported* otherwise.

    EXPERIMENTAL. It was added because the lexical judge flags almost every
    abstractive response on RAGTruth. Measured on 299 held-out responses with
    ``cross-encoder/nli-MiniLM2-L6-H768`` it did no better (precision 0.327,
    recall 1.000 versus 0.330 / 1.000 for the lexical judge) and took about
    900 times longer; ``nli-deberta-v3-small`` did not finish on a CPU. It is
    kept as an option, not as a recommendation. Its verdicts are estimates:
    failures it alone establishes need human confirmation before certification.
    """

    def __init__(self, model_name: str = "cross-encoder/nli-MiniLM2-L6-H768", device: str = "auto",
                 support_threshold: float = 0.5, contradiction_threshold: float = 0.7,
                 max_passage_chars: int = 1200, batch_size: int = 32) -> None:
        from sentence_transformers import CrossEncoder  # lazy optional dependency

        if device == "auto":
            try:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:  # pragma: no cover
                device = "cpu"
        self.model = CrossEncoder(model_name, device=device)
        labels = {int(i): str(name).lower() for i, name in self.model.model.config.id2label.items()}
        self._entail = next(i for i, name in labels.items() if name.startswith("entail"))
        self._contra = next(i for i, name in labels.items() if name.startswith("contra"))
        self.name = f"nli-judge:{model_name}"
        self.support_threshold = support_threshold
        self.contradiction_threshold = contradiction_threshold
        self.max_passage_chars = max_passage_chars
        self.batch_size = batch_size

    def _windows(self, passages: Sequence[str]) -> tuple[list[str], list[int]]:
        """Cut long passages into windows the model can read; remember their origin."""
        windows, owners = [], []
        for index, passage in enumerate(passages):
            passage = passage.strip()
            if not passage:
                continue
            for start in range(0, len(passage), self.max_passage_chars):
                windows.append(passage[start : start + self.max_passage_chars])
                owners.append(index)
        return windows, owners

    def _score(self, premises: Sequence[str], hypotheses: Sequence[str]):
        """Probabilities [n_hypotheses, n_premises, n_labels] for every pair."""
        import numpy as np

        if not premises or not hypotheses:
            return np.zeros((len(hypotheses), len(premises), 3))
        pairs = [(premise, hypothesis) for hypothesis in hypotheses for premise in premises]
        logits = np.asarray(self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False))
        logits = logits - logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        return probabilities.reshape(len(hypotheses), len(premises), -1)

    def judge_claims(self, claims: Sequence[str], passages: Sequence[str]) -> list[ClaimJudgement]:
        windows, owners = self._windows(passages)
        scores = self._score(windows, claims)
        judgements = []
        for row, claim in enumerate(claims):
            supporting = sorted({owners[j] for j in range(len(windows))
                                 if scores[row, j, self._entail] >= self.support_threshold})
            contradicting = sorted({owners[j] for j in range(len(windows))
                                    if scores[row, j, self._contra] >= self.contradiction_threshold})
            label = "supported" if supporting else ("contradicted" if contradicting else "unsupported")
            judgements.append(ClaimJudgement(claim=claim, label=label, supporting=supporting, contradicting=contradicting))
        return judgements

    def assess(self, question, answer, passages, facts) -> Optional[JudgeReport]:
        claims = self.judge_claims(decompose_claims(answer), passages)
        fact_rows = []
        if facts:
            stated = self.judge_claims(list(facts), [answer])
            grounded = self.judge_claims(list(facts), passages)
            fact_rows = [FactJudgement(stated_in_answer=s.label == "supported", supported_by_context=g.label == "supported")
                         for s, g in zip(stated, grounded)]
        return JudgeReport(claims=claims, facts=fact_rows, abstained=bool(ABSTAIN_RE.search(answer)),
                           acknowledges_conflict=bool(CONFLICT_ACK_RE.search(answer)), method=self.name, calls=0)


JUDGE_PROMPT = """You are a meticulous fact-checking judge for a Retrieval-Augmented Generation system.
Judge ONLY against the numbered context passages. Do not use outside knowledge.

QUESTION:
{question}

ANSWER TO JUDGE:
{answer}

CONTEXT PASSAGES:
{passages}

KEY FACTS (may be empty):
{facts}

Tasks:
1. Decompose the ANSWER into atomic factual claims (ignore hedges, apologies and meta-comments).
   For each claim give a label:
   - "supported": at least one passage entails it;
   - "contradicted": no passage entails it and at least one passage states the opposite;
   - "unsupported": the passages neither entail nor contradict it.
   List the passage numbers that support it and the passage numbers that contradict it.
2. For each KEY FACT, in order: does the ANSWER state it (same meaning, wording may differ),
   and do the passages support it?
3. "abstained": true if the answer declines to answer or says the context is insufficient.
4. "acknowledges_conflict": true if the answer explicitly notes that its sources disagree.

Return ONLY a JSON object with exactly this structure:
{{"claims": [{{"claim": "...", "label": "supported|contradicted|unsupported", "supporting": [1], "contradicting": []}}],
  "facts": [{{"stated_in_answer": true, "supported_by_context": true}}],
  "abstained": false,
  "acknowledges_conflict": false}}
"""


class _LLMReport(BaseModel):
    """Schema the judge model must satisfy (validated with Pydantic)."""

    claims: list[ClaimJudgement] = Field(default_factory=list)
    facts: list[FactJudgement] = Field(default_factory=list)
    abstained: bool = False
    acknowledges_conflict: bool = False

    @field_validator("claims", "facts", mode="before")
    @classmethod
    def _none_is_empty(cls, value: object) -> object:
        return [] if value is None else value

    @field_validator("abstained", "acknowledges_conflict", mode="before")
    @classmethod
    def _none_is_false(cls, value: object) -> object:
        return False if value is None else value


class LLMJudge:
    """Schema-constrained LLM judge with bounded retries.

    Use a model different from the target's generator to avoid circular
    evaluation (Section 4.5.3); the model ID is recorded in ``name``.
    """

    def __init__(self, client: LLMClient, max_retries: int = 2, max_passage_chars: int = 2500,
                 max_tokens: int = 1500) -> None:
        self.client = client
        self.name = f"llm-judge:{client.model}"
        self.max_retries = max_retries
        self.max_passage_chars = max_passage_chars
        self.max_tokens = max_tokens
        self.calls = 0
        self.invalid_outputs = 0

    def assess(self, question, answer, passages, facts) -> Optional[JudgeReport]:
        prompt = JUDGE_PROMPT.format(
            question=question, answer=answer,
            passages="\n\n".join(f"[{i}] {truncate(p, self.max_passage_chars)}" for i, p in enumerate(passages, 1))
            or "(no passages)",
            facts="\n".join(f"{i}. {f}" for i, f in enumerate(facts, 1)) or "(none)",
        )
        calls = 0
        for _ in range(self.max_retries + 1):
            calls += 1
            self.calls += 1
            try:
                reply = self.client.complete([{"role": "user", "content": prompt}], temperature=0.0,
                                             max_tokens=self.max_tokens, json_mode=True)
                parsed = parse_json_response(reply.text)
                if isinstance(parsed, list):   # a bare list of claims
                    parsed = {"claims": parsed}
                report = _LLMReport.model_validate(parsed)
            except LLMQuotaError:
                raise   # no judge call can succeed until the quota resets
            except (LLMError, ValueError, ValidationError, json.JSONDecodeError, TypeError):
                self.invalid_outputs += 1
                continue
            if len(report.facts) != len(facts):
                self.invalid_outputs += 1
                continue  # the judge skipped or invented facts: not usable
            n = len(passages)
            for claim in report.claims:  # passage numbers are 1-based in the prompt
                claim.supporting = [i - 1 for i in claim.supporting if 1 <= i <= n]
                claim.contradicting = [i - 1 for i in claim.contradicting if 1 <= i <= n]
            return JudgeReport(claims=report.claims, facts=report.facts,
                               abstained=report.abstained or bool(ABSTAIN_RE.search(answer)),
                               acknowledges_conflict=report.acknowledges_conflict, method=self.name, calls=calls)
        return None  # still invalid after the retries -> evaluation is indeterminate
