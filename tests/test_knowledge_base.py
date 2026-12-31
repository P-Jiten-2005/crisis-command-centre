"""Knowledge base search and seed data loading: a real Chroma database with fake embeddings."""

import json
import shutil

import pytest
from chromadb import EmbeddingFunction
from chromadb.api.rust import RustBindingsAPI
from chromadb.errors import InternalError

from agents.safeguards import PromptInjectionDetector
from knowledge_base.ingest import DATA_DIR, KnowledgeBaseIngestor, ingest_if_empty, main
from knowledge_base.vector_store import KnowledgeBase


class WordCountEmbedding(EmbeddingFunction):
    """Turns text into counts of a few words, so similarity is easy to predict. No model download."""

    WORDS = ("flood", "ransomware", "fire", "hospital")

    def __init__(self) -> None:
        pass

    def __call__(self, input):
        # The small last value avoids an all-zero vector, which has no direction to compare.
        return [[float(text.lower().count(word)) for word in self.WORDS] + [0.01] for text in input]

    # Chroma stores these to recognise the embedding later.
    @staticmethod
    def name():
        return "word-count"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return WordCountEmbedding()


@pytest.fixture
def index_cache(monkeypatch):
    """Sets how many search indexes Chroma keeps in memory. Normally this depends on the operating system."""
    real_start = RustBindingsAPI.start

    def _set(size):
        def start(api):
            api.hnsw_cache_size = size
            real_start(api)

        monkeypatch.setattr(RustBindingsAPI, "start", start)

    return _set


@pytest.fixture
def kb(tmp_path, monkeypatch, index_cache):
    """An empty knowledge base in a temporary folder.

    The large cache keeps a known bug out of the other tests. At the Windows default it hits about 1 knowledge
    base in 64, at random. ``test_small_collection_stays_searchable`` covers the bug itself.
    """
    index_cache(1_000)
    monkeypatch.setattr(KnowledgeBase, "_load_embedding_function", staticmethod(lambda name: WordCountEmbedding()))
    return KnowledgeBase(tmp_path / "chroma", "fake-model")


@pytest.fixture
def filled_kb(kb):
    """Two flood protocols and one ransomware protocol, plus one past incident."""
    kb.upsert(
        "protocol",
        ids=["FLOOD", "FLOOD-HOSPITAL", "RANSOM"],
        documents=["flood", "flood hospital", "ransomware"],
        metadatas=[
            {"title": "Flood plan", "category": "NATURAL_DISASTER"},
            {"title": "Hospital flood plan", "category": "NATURAL_DISASTER"},
            {"title": "Ransomware plan", "category": "CYBER_ATTACK"},
        ],
    )
    kb.upsert("incident", ids=["INC"], documents=["fire"], metadatas=[{"title": "Fire", "category": "PUBLIC_SAFETY"}])
    return kb


def ids(documents):
    return [d.doc_id for d in documents]


# --- Search ---


def test_most_similar_comes_first(filled_kb):
    results = filled_kb.search_protocols("flood", k=3)
    assert ids(results) == ["FLOOD", "FLOOD-HOSPITAL", "RANSOM"]
    assert [d.similarity for d in results] == pytest.approx([1.0, 0.707, 0.0], abs=0.01)
    assert (results[0].title, results[0].content, results[0].doc_type) == ("Flood plan", "flood", "protocol")


def test_k_limits_the_results(filled_kb):
    assert ids(filled_kb.search_protocols("flood", k=1)) == ["FLOOD"]


def test_incidents_and_protocols_are_searched_separately(filled_kb):
    assert ids(filled_kb.search_incidents("flood", k=5)) == ["INC"]


def test_category_filter_hides_better_matches_in_other_categories(filled_kb):
    """Why a wrong category from the analysis agent loses the right protocol (Phase 4, item 5)."""
    assert ids(filled_kb.search_protocols("flood", k=3, category="CYBER_ATTACK")) == ["RANSOM"]


@pytest.mark.parametrize("search", ["search_protocols", "search_incidents"])
def test_category_without_documents_falls_back_to_all(filled_kb, search):
    unfiltered = ids(getattr(filled_kb, search)("flood", k=3))
    assert unfiltered
    assert ids(getattr(filled_kb, search)("flood", k=3, category="OTHER")) == unfiltered


def test_empty_knowledge_base_or_query_returns_nothing(kb):
    assert kb.search_protocols("flood") == []
    kb.upsert("protocol", ids=["A"], documents=["flood"], metadatas=[{"title": "A"}])
    assert kb.search_protocols("   ") == []


# --- Storage ---


def test_upsert_replaces_a_document_with_the_same_id(filled_kb):
    filled_kb.upsert("protocol", ids=["FLOOD"], documents=["fire"], metadatas=[{"title": "New"}])
    assert filled_kb.counts()["protocols"] == 3
    assert filled_kb.search_protocols("fire", k=1)[0].title == "New"


def test_metadata_is_simplified_for_chroma(kb):
    kb.upsert("incident", ids=["A"], documents=["flood"], metadatas=[{"title": "A", "tags": ["x", "y"], "people": None}])
    assert kb.search_incidents("flood")[0].metadata == {"title": "A", "tags": "x, y"}


def test_unknown_document_type_is_rejected(kb):
    with pytest.raises(ValueError, match="Unknown doc_type"):
        kb.upsert("recipe", ids=["A"], documents=["x"], metadatas=[{"title": "A"}])


# --- Seed data ---


def test_seed_data_loads_completely(kb):
    expected = {
        f"{name}s": len(json.loads((DATA_DIR / f"{name}s.json").read_text("utf-8"))) for name in ("incident", "protocol")
    }
    assert ingest_if_empty(kb) == expected
    assert kb.counts() == expected  # smaller if two entries shared an ID
    assert ingest_if_empty(kb) is None  # already filled


@pytest.mark.xfail(
    reason="A small index is only in memory, and is lost when Chroma's cache pushes it out",
    raises=InternalError,
)
def test_small_collection_stays_searchable(tmp_path, kb, index_cache):
    """Chroma writes an index to disk only after 1,000 records. Until then it is only in the cache.

    The cache has 64 slots. At the Windows default size each slot holds one index, so another collection in the
    same slot pushes the first one out, and searches fail until the database is reopened. IDs are random, so
    collections are added until two share a slot.
    """
    index_cache(102)  # the default on Windows: 512 open files // 5
    small = KnowledgeBase(tmp_path / "small", "fake-model")
    ingest_if_empty(small)
    for n in range(1_000):  # the chance of never sharing a slot is about 1 in 7 million
        other = small._client.create_collection(f"other-{n}", embedding_function=None)
        other.upsert(ids=["A"], embeddings=[[1.0, 0.0]])
        other.query(query_embeddings=[[1.0, 0.0]], n_results=1)
        assert small.search_incidents("flood")


def test_no_seed_document_looks_like_an_attack():
    """The RAG agent silently drops documents that the injection filter flags."""
    ingestor = KnowledgeBaseIngestor(knowledge_base=None)
    detector = PromptInjectionDetector()
    records = [*ingestor.load_incidents(), *ingestor.load_protocols()]
    assert [r.id for r in records if detector.check(r.to_document()).is_injection] == []


def test_reset_removes_old_documents(filled_kb):
    KnowledgeBaseIngestor(filled_kb).ingest(reset=True)
    assert "RANSOM" not in ids(filled_kb.search_protocols("ransomware", k=50))


def test_command_line_loads_data(kb, monkeypatch, capsys):
    monkeypatch.setattr("knowledge_base.vector_store.get_knowledge_base", lambda: kb)
    assert main([]) == 0
    assert "Ingestion complete" in capsys.readouterr().out


def test_invalid_data_file_does_not_wipe_the_knowledge_base(filled_kb, tmp_path, monkeypatch):
    monkeypatch.setattr("knowledge_base.vector_store.get_knowledge_base", lambda: filled_kb)
    shutil.copy(DATA_DIR / "incidents.json", tmp_path)
    (tmp_path / "protocols.json").write_text('[{"id": "BROKEN"}]', "utf-8")
    assert main(["--reset", "--data-dir", str(tmp_path)]) == 1
    assert filled_kb.counts() == {"incidents": 1, "protocols": 3}
