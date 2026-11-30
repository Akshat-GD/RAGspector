"""Shared fixtures.

The whole suite runs in deterministic mock mode: no network, no model download,
no API key. ``mock_run`` executes the complete pipeline once per test session on
a small synthetic benchmark and is reused by the integration tests.
"""

from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")  # headless figures
# Isolation from the developer's real configuration: never read .env, and drop
# any RAGSPECTOR_* variable (API keys, RAGSPECTOR_DATA_DIR) already exported.
os.environ["RAGSPECTOR_NO_DOTENV"] = "1"
for _name in [n for n in os.environ if n.startswith("RAGSPECTOR_") and n != "RAGSPECTOR_NO_DOTENV"]:
    del os.environ[_name]

import pytest

from ragspector.config import Settings
from ragspector.evaluation.evaluator import Evaluator
from ragspector.kb.embeddings import HashingEmbedder
from ragspector.kb.vector_store import NumpyVectorStore
from ragspector.pipeline import Pipeline
from ragspector.rag.adapter import InBuiltRAG
from ragspector.rag.generators import MockGenerator
from ragspector.schemas import BenchmarkCase, GoldEvidence, KeyFact


def small_settings(data_dir: str, **target) -> Settings:
    settings = Settings.mock(data_dir=data_dir)
    settings.benchmark.n_cases = 20
    settings.experiment.n_seeds = 4
    settings.experiment.budgets = [10, 20]
    settings.experiment.bootstrap_samples = 300
    settings.experiment.ablations = False
    for key, value in target.items():
        setattr(settings.target, key, value)
    return settings


@pytest.fixture(scope="session")
def mock_run(tmp_path_factory):
    """A complete mock pipeline run (all stages) shared by the session."""
    settings = small_settings(str(tmp_path_factory.mktemp("mock_run")))
    pipeline = Pipeline(settings, log=None)
    result = pipeline.run_all(force=True)
    result["pipeline"] = pipeline
    result["settings"] = settings
    return result


# --------------------------------------------------------------------------- #
# A tiny hand-written knowledge base for precise unit tests
# --------------------------------------------------------------------------- #
TINY_DOCS = [
    ("doc_a_0", "Alpha River", "The Alpha River is 310 kilometres long. The Alpha River rises in the Grey Mountains."),
    ("doc_b_0", "Beta River", "The Beta River is 120 kilometres long. The Beta River rises in the Red Hills."),
    ("doc_c_0", "Gamma Lake", "Gamma Lake covers 45 square kilometres. Gamma Lake is fed by the Alpha River."),
    ("doc_d_0", "Delta Town", "Delta Town was founded in 1790 by Mira Stone. Delta Town lies on the Beta River."),
    ("doc_e_0", "Epsilon Peak", "Epsilon Peak is 2,410 metres high. Epsilon Peak is part of the Grey Mountains."),
    ("doc_f_0", "Zeta Forest", "Zeta Forest is known for its ancient oak trees. Zeta Forest borders Gamma Lake."),
    ("doc_g_0", "Eta Bridge", "Eta Bridge was completed in 1902. Eta Bridge crosses the Alpha River near Delta Town."),
]


@pytest.fixture()
def tiny_store():
    embedder = HashingEmbedder()
    store = NumpyVectorStore(name="tiny")
    store.add([d[0] for d in TINY_DOCS], embedder.embed([d[2] for d in TINY_DOCS]), [d[2] for d in TINY_DOCS],
              [{"title": d[1], "article_id": d[0].split("_")[1]} for d in TINY_DOCS])
    return embedder, store


@pytest.fixture()
def tiny_rag(tiny_store):
    embedder, store = tiny_store
    return InBuiltRAG(embedder, store, MockGenerator(), baseline_top_k=5, name="tiny-rag")


@pytest.fixture()
def tiny_case():
    return BenchmarkCase(
        case_id="case_alpha", query="How long is the Alpha River?",
        reference_answer="The Alpha River is 310 kilometres long.",
        gold_evidence=[GoldEvidence(document_id="doc_a_0", title="Alpha River", text=TINY_DOCS[0][2],
                                    supporting_quote="The Alpha River is 310 kilometres long.")],
        gold_evidence_ids=["doc_a_0"], task_type="factual", key_facts=[KeyFact(text="310")],
        metadata={"gold_article_ids": ["a"]},
    )


@pytest.fixture()
def evaluator():
    return Evaluator(embedder=HashingEmbedder())
