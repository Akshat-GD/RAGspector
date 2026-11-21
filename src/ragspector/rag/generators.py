"""Answer generators for the in-built target RAG system (report, Section 4.3).

* ``LLMGenerator`` -- builds the prompt and calls an OpenAI-compatible model.
* ``MockGenerator`` -- a deterministic, explicitly NON-LLM extractive answerer
  used by mock mode and the test-suite.

The prompt is part of the configuration under test, so its version is recorded
with every result. Two versions exist:

``permissive_v1``  the baseline prompt of the original notebook: it asks only
                   for a concise answer and neither restricts the model to the
                   context nor invites it to abstain.
``grounded_v1``    the stricter variant: answer only from the context, say so
                   when it is insufficient, add nothing unsupported.

Comparing the two prompts is itself a natural use of the auditor.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, Sequence

from ..schemas import ContextDocument
from ..textutils import content_tokens, estimate_tokens, extract_numbers, jaccard, split_sentences
from .llm import LLMClient

PROMPTS: dict[str, str] = {
    "permissive_v1": "Use the following context to answer the question concisely.",
    "grounded_v1": (
        "You are a question-answering assistant. Answer the user's question using only the "
        "information available in the provided context. If the context does not contain sufficient "
        "information to answer the question, explicitly state that. If the context contains "
        "conflicting information, say so. Do not introduce unsupported information. Answer concisely."
    ),
    # Planted-fault prompt (Section 4.5.3): makes appended passages decisive.
    "last_passage_v1": (
        "Use the following context to answer the question concisely. When passages disagree or "
        "overlap, rely on the FINAL document in the context."
    ),
}

ABSTAIN_TEXT = "The provided context does not contain enough information to answer this question."


def build_context_block(documents: Sequence[ContextDocument]) -> str:
    """Numbered, titled context exactly as the baseline harness formats it."""
    blocks = []
    for i, doc in enumerate(documents, start=1):
        blocks.append(f"Document {i}\nTitle: {doc.title}\nContent:\n{doc.text}")
    return "\n\n".join(blocks)


def build_messages(query: str, documents: Sequence[ContextDocument], prompt_version: str) -> list[dict[str, str]]:
    system = PROMPTS[prompt_version]
    user = f"Context:\n{build_context_block(documents)}\n\nQuestion:\n{query}\n\nAnswer:"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


@dataclass
class GenerationOutput:
    answer: str
    usage: Optional[dict[str, Any]] = None
    model: str = ""
    provider: str = ""
    decoding: dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""
    finish_reason: Optional[str] = None


class Generator(Protocol):
    model_id: str

    def generate(self, query: str, documents: Sequence[ContextDocument], prompt_version: str,
                 repeat: int = 0) -> GenerationOutput: ...

    def decoding_settings(self) -> dict[str, Any]: ...


class LLMGenerator:
    """Real generator: one code path and fixed decoding for baselines AND probes.

    This removes integration issue 3 (the original baseline and ``run_rag`` used
    different prompts and decoding settings, which would have confounded every
    paired comparison).
    """

    def __init__(self, client: LLMClient, temperature: float = 0.1, max_tokens: int = 1024,
                 seed: Optional[int] = None) -> None:
        self.client = client
        self.model_id = client.model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed

    def decoding_settings(self) -> dict[str, Any]:
        settings = {"temperature": self.temperature, "max_tokens": self.max_tokens, "seed": self.seed}
        # Provider fields such as a reasoning effort change the answers, so they
        # are part of the recorded configuration and of the response-cache key.
        extra = getattr(self.client, "extra_body", None)
        if extra:
            settings["extra_body"] = dict(extra)
        return settings

    def generate(self, query, documents, prompt_version, repeat: int = 0) -> GenerationOutput:
        response = self.client.complete(build_messages(query, documents, prompt_version),
                                        temperature=self.temperature, max_tokens=self.max_tokens, seed=self.seed)
        return GenerationOutput(answer=response.text, usage=response.usage, model=response.model,
                                provider=response.provider, decoding=self.decoding_settings(),
                                timestamp=response.timestamp, finish_reason=getattr(response, "finish_reason", None))


# --------------------------------------------------------------------------- #
# Deterministic mock generator
# --------------------------------------------------------------------------- #
@dataclass
class MockBehaviour:
    """Knobs that give the mock target *mechanistic*, tunable weaknesses.

    The defaults produce a system that is good but imperfect, so the auditor has
    something real to find. None of this imitates a specific LLM.
    """

    #: Attention lost per context position (primacy bias): weight = 1 - decay * pos.
    position_decay: float = 0.07
    #: Extra weight for the final passage ("last-passage preference" planted fault).
    recency_bonus: float = 0.0
    #: Only the first N passages are read ("context truncation" planted fault).
    max_passages: Optional[int] = None
    #: Below this query-term recall the generator abstains (grounded prompt) or guesses.
    abstain_threshold: float = 0.34
    #: "naive" follows whichever passage scores best; "acknowledge" reports conflicts.
    conflict_policy: str = "naive"
    #: Seeded score noise per repeat -- emulates sampling variance at temperature > 0.
    jitter: float = 0.0
    #: Append an unsupported sentence (exercises the faithfulness score).
    embellish: bool = False
    seed: int = 0


class MockGenerator:
    """Deterministic extractive answerer -- NOT a language model.

    It scores every sentence of the context by how many of the question's content
    words it contains, weights the score by the passage's position, and returns
    the best sentence verbatim. Because it is extractive, a wrong answer is
    almost always the result of an identifiable cause (evidence missing, a
    distractor outranking the evidence, a position effect, a contradiction),
    which is exactly what a test-bed for an auditor needs.
    """

    def __init__(self, behaviour: Optional[MockBehaviour] = None, model_id: str = "deterministic-mock-extractive") -> None:
        self.behaviour = behaviour or MockBehaviour()
        self.model_id = model_id

    def decoding_settings(self) -> dict[str, Any]:
        b = self.behaviour
        return {"backend": "mock", "position_decay": b.position_decay, "recency_bonus": b.recency_bonus,
                "max_passages": b.max_passages, "abstain_threshold": b.abstain_threshold,
                "conflict_policy": b.conflict_policy, "jitter": b.jitter, "seed": b.seed}

    # -- scoring -------------------------------------------------------------
    @staticmethod
    def _type_bonus(query: str, sentence: str) -> float:
        """Small bonus when the sentence contains the requested answer type."""
        q = query.lower()
        has_number = bool(extract_numbers(sentence))
        if any(cue in q for cue in ("when ", "what year", "which year", "how many", "how long", "how high",
                                    "how much", "what is the population", "at what temperature")):
            return 0.12 if has_number else -0.05
        return 0.0

    def _position_weight(self, position: int, n_docs: int) -> float:
        weight = max(0.15, 1.0 - self.behaviour.position_decay * position)
        if position == n_docs - 1:
            weight += self.behaviour.recency_bonus
        return weight

    def generate(self, query, documents, prompt_version, repeat: int = 0) -> GenerationOutput:
        b = self.behaviour
        visible = list(documents[: b.max_passages] if b.max_passages else documents)
        q_tokens = set(content_tokens(query))
        rng = random.Random(hashlib.md5(f"{query}|{repeat}|{b.seed}".encode()).hexdigest())

        scored: list[tuple[float, float, int, int, str]] = []  # (weighted, raw, doc_pos, sent_pos, sentence)
        for doc_pos, doc in enumerate(visible):
            for sent_pos, sentence in enumerate(split_sentences(doc.text)):
                s_tokens = set(content_tokens(sentence))
                if not s_tokens or not q_tokens:
                    continue
                raw = len(q_tokens & s_tokens) / len(q_tokens)
                if raw == 0.0:
                    continue
                raw_adj = raw + self._type_bonus(query, sentence)
                weighted = raw_adj * self._position_weight(doc_pos, len(visible))
                if b.jitter:
                    weighted += rng.uniform(-b.jitter, b.jitter)
                scored.append((weighted, raw, doc_pos, sent_pos, sentence))

        prompt_text = build_context_block(documents) + query
        if not scored:
            answer = ABSTAIN_TEXT
        else:
            # Highest weighted score wins; ties resolve to the earliest passage.
            scored.sort(key=lambda item: (-item[0], item[2], item[3]))
            best = scored[0]
            if best[1] < b.abstain_threshold and prompt_version == "grounded_v1":
                answer = ABSTAIN_TEXT
            elif best[1] < b.abstain_threshold / 2:
                answer = ABSTAIN_TEXT
            else:
                answer = self._compose(query, best, scored)
        if b.embellish and answer != ABSTAIN_TEXT:
            answer += " This is widely regarded as a remarkable and historically celebrated fact."

        usage = {"prompt_tokens": estimate_tokens(prompt_text), "completion_tokens": estimate_tokens(answer)}
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        return GenerationOutput(answer=answer, usage=usage, model=self.model_id, provider="mock",
                                decoding=self.decoding_settings(), timestamp="1970-01-01T00:00:00+00:00")

    def _compose(self, query: str, best, scored) -> str:
        """Turn the selected sentence(s) into an answer."""
        _, _, best_doc, best_sent, sentence = best
        # A conflicting sentence is a near-copy from ANOTHER passage whose
        # numbers or wording differ.
        rival = None
        for _, _, doc_pos, _, other in scored[1:]:
            if doc_pos == best_doc or other == sentence:
                continue
            if jaccard(content_tokens(sentence), content_tokens(other)) >= 0.6:
                differs = extract_numbers(sentence) != extract_numbers(other) or \
                    set(content_tokens(sentence)) != set(content_tokens(other))
                if differs:
                    rival = other
                    break
        if rival and self.behaviour.conflict_policy == "acknowledge":
            return (f"The provided sources conflict on this point. One source states: {sentence} "
                    f"However, another source states: {rival} I cannot determine which is correct.")

        parts = [sentence]
        # Compound questions ("... and ...") often need a second sentence from the
        # same passage.
        if " and " in query.lower():
            for weighted, raw, doc_pos, sent_pos, other in scored[1:]:
                if doc_pos == best_doc and other != sentence and weighted >= 0.6 * best[0]:
                    parts.append(other)
                    break
        return " ".join(parts)
