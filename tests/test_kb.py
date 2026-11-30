"""Data and index layer: chunking, embeddings, vector store, ingestion (TC-01..TC-05)."""

import numpy as np
import pytest

from ragspector.kb.chunking import RecursiveCharacterSplitter, expected_chunk_count
from ragspector.kb.embeddings import HashingEmbedder
from ragspector.kb.ingest import build_knowledge_base, chunk_articles, index_completeness
from ragspector.kb.vector_store import NumpyVectorStore
from ragspector.schemas import ContextDocument
from ragspector.textutils import normalize_text, split_sentences, squad_normalize

LONG_TEXT = "\n\n".join(
    " ".join(f"Sentence number {i} of paragraph {p} talks about topic {p * 7 + i}." for i in range(12))
    for p in range(8)
)


# -- text utilities ------------------------------------------------------------
def test_normalize_text_follows_the_four_steps():
    assert normalize_text("  Hello,   WORLD!\n N–H ") == "hello world nh"


def test_squad_normalize_removes_articles_and_punctuation():
    assert squad_normalize("The Alpha River, a river.") == "alpha river river"


def test_sentence_splitter_is_deterministic():
    text = "First fact. Second fact! Third fact?\nFourth line."
    assert split_sentences(text) == ["First fact.", "Second fact!", "Third fact?", "Fourth line."]


# -- chunking --------------------------------------------------------------------
def test_chunks_respect_the_size_limit():
    splitter = RecursiveCharacterSplitter(chunk_size=300, chunk_overlap=50)
    chunks = splitter.split_text(LONG_TEXT)
    assert len(chunks) > 5
    assert all(0 < len(c) <= 300 for c in chunks)


def test_chunks_cover_the_whole_text_and_overlap():
    splitter = RecursiveCharacterSplitter(chunk_size=300, chunk_overlap=80)
    chunks = splitter.split_text(LONG_TEXT)
    # Every sentence of the source appears in at least one chunk.
    for sentence in split_sentences(LONG_TEXT):
        assert any(sentence in c for c in chunks), sentence
    # Consecutive chunks of the same paragraph share text (the overlap).
    assert any(chunks[i][-30:] in chunks[i + 1] for i in range(len(chunks) - 1))


def test_short_text_is_a_single_chunk():
    assert RecursiveCharacterSplitter(1500, 200).split_text("A short article.") == ["A short article."]


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        RecursiveCharacterSplitter(chunk_size=100, chunk_overlap=100)


def test_expected_chunk_count_formula():
    # Eq. 3.1: ceil((n - O) / (L - O))
    assert expected_chunk_count(1500) == 1
    assert expected_chunk_count(2800) == 2
    assert expected_chunk_count(10_000) == 8  # ceil(9800 / 1300)


def test_splitter_is_deterministic():
    splitter = RecursiveCharacterSplitter(400, 60)
    assert splitter.split_text(LONG_TEXT) == splitter.split_text(LONG_TEXT)


# -- embeddings (Eq. 3.2) -----------------------------------------------------------
def test_hashing_embedder_is_normalised_and_deterministic():
    embedder = HashingEmbedder()
    a = embedder.embed(["The Alpha River is long.", "Completely different words here."])
    b = HashingEmbedder().embed(["The Alpha River is long.", "Completely different words here."])
    assert a.shape == (2, 384)
    np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)
    np.testing.assert_array_equal(a, b)


def test_hashing_embedder_ranks_related_text_higher():
    embedder = HashingEmbedder()
    q, related, unrelated = embedder.embed(["length of the Alpha River", "The Alpha River is 310 kilometres long.",
                                            "Zeta Forest has ancient oak trees."])
    assert float(q @ related) > float(q @ unrelated)


def test_typos_degrade_similarity_gracefully():
    embedder = HashingEmbedder()
    clean, typo, other = embedder.embed(["founded population kilometres", "foudned popluation kilometres",
                                         "ancient oak trees"])
    assert float(clean @ typo) > float(clean @ other)
    assert float(clean @ typo) < 0.999


# -- vector store (Eqs. 3.3, 3.4) -------------------------------------------------------
def test_query_returns_ordered_results_with_squared_distance(tiny_store):
    embedder, store = tiny_store
    query = embedder.embed(["How long is the Alpha River?"])[0]
    results = store.query(query, 5)
    assert results[0].chunk_id == "doc_a_0"
    distances = [r.distance for r in results]
    assert distances == sorted(distances)
    # d = 2 - 2 cos  <=>  cos = 1 - d/2  (issue 5: NOT 1 - d)
    cos = float(store.embedding_of("doc_a_0") @ query)
    assert results[0].distance == pytest.approx(2 - 2 * cos, abs=1e-5)
    assert results[0].similarity == pytest.approx(cos, abs=1e-5)


def test_top3_is_a_prefix_of_top5(tiny_store):
    embedder, store = tiny_store
    query = embedder.embed(["Which river rises in the Grey Mountains?"])[0]
    assert [d.chunk_id for d in store.query(query, 3)] == [d.chunk_id for d in store.query(query, 5)][:3]


def test_store_roundtrip(tmp_path, tiny_store):
    embedder, store = tiny_store
    store.save(tmp_path / "index")
    loaded = NumpyVectorStore.load(tmp_path / "index")
    assert loaded.count() == store.count() == 7
    query = embedder.embed(["Delta Town founded"])[0]
    assert [d.chunk_id for d in loaded.query(query, 4)] == [d.chunk_id for d in store.query(query, 4)]
    assert loaded.get(["doc_d_0"])[0].title == "Delta Town"


def test_duplicate_chunk_ids_are_rejected(tiny_store):
    embedder, store = tiny_store
    with pytest.raises(ValueError):
        store.add(["doc_a_0"], embedder.embed(["x"]), ["x"], [{}])


def test_get_preserves_order_and_skips_unknown_ids(tiny_store):
    _, store = tiny_store
    assert [d.chunk_id for d in store.get(["doc_c_0", "missing", "doc_a_0"])] == ["doc_c_0", "doc_a_0"]


# -- ingestion (FR1-FR3) ---------------------------------------------------------------
ARTICLES = [{"id": "12", "title": "Anarchism", "url": "u1", "text": LONG_TEXT},
            {"id": "25", "title": "Autism", "url": "u2", "text": "Short article about a topic."}]


def test_chunk_ids_are_deterministic_and_carry_metadata():
    splitter = RecursiveCharacterSplitter(300, 50)
    first = list(chunk_articles(ARTICLES, splitter))
    second = list(chunk_articles(ARTICLES, splitter))
    # Issue 1: rebuilding must reproduce every chunk ID.
    assert [c["chunk_id"] for c in first] == [c["chunk_id"] for c in second]
    assert first[0]["chunk_id"] == "doc_12_0" and first[-1]["chunk_id"] == "doc_25_0"
    assert len({c["chunk_id"] for c in first}) == len(first)
    for index, chunk in enumerate(first):  # FR2: article-level metadata on every chunk
        assert {"article_id", "title", "url", "chunk_no", "doc_index", "content_length"} <= set(chunk["metadata"])
        assert chunk["metadata"]["doc_index"] == index


def test_build_knowledge_base_and_completeness():
    store = NumpyVectorStore()
    stats = build_knowledge_base(ARTICLES, HashingEmbedder(), store, RecursiveCharacterSplitter(300, 50), batch_size=4)
    assert stats["articles"] == 2 and stats["chunks"] == store.count() > 2
    completeness = index_completeness(store)  # TC-05
    assert completeness["articles"] == 2 and completeness["chunks"] == stats["chunks"]


def test_context_document_similarity_is_none_without_distance():
    assert ContextDocument(chunk_id="x", text="t").similarity is None
