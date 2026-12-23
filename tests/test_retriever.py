"""任务 4 专项测试。真实 Chroma、jieba、BM25，只替代付费的向量化请求。"""

import pytest

from src import config, embedder, retriever
from src.models import Chunk, Subject, DocType

DS, OS = Subject.DS, Subject.OS
EXAM = DocType.EXAM


def chunk(i, text, subject=DS, kind=DocType.NOTES):
    return Chunk(f"doc:{i}", "doc", text, subject, kind, i+1, "第二章",
                 2024 if kind == EXAM else None, str(i+1) if kind == EXAM else "")


@pytest.fixture
def env(monkeypatch, tmp_path):
    calls = []

    # “偏离”与查询向量正交，用来验证只有关键词命中的候选也能进入结果。
    def embed(texts):
        calls.append(list(texts))
        return [[0., 1., 0.] if "偏离" in t else [1., 0., 0.] for t in texts]

    monkeypatch.setattr(embedder, "embed", embed)
    monkeypatch.setattr(retriever, "_INDEX_DIR", tmp_path / "chroma")
    return retriever.HybridRetriever(), calls


def test_empty_and_invalid_query_never_billed(env):
    r, calls = env
    assert r.search("栈") == []
    r.index([])
    assert r.search("栈") == []
    assert not calls
    r.index([chunk(0, "栈")])
    calls.clear()
    assert r.search("  ") == [] and r.search("栈", top_k=0) == []
    assert r.search("栈", top_k=-1) == []
    assert r.search("栈", subject=OS) == [] and r.search("栈", doc_type=EXAM) == []
    assert not calls


def test_weights_both_channels_and_tie_break(env, monkeypatch):
    r, _ = env
    r.index([chunk(0, "队列"), chunk(1, "偏离 TCP 三次握手"), chunk(2, "栈")])
    hits = r.search("tcp 三次握手")
    assert len(hits) == 3 and len({x.chunk.chunk_id for x in hits}) == 3
    assert [h.score for h in hits] == sorted([h.score for h in hits], reverse=True)
    for h in hits:
        assert 0 <= h.vector_score <= 1 and 0 <= h.bm25_score <= 1
        assert h.score == pytest.approx(.6*h.vector_score + .4*h.bm25_score)
    assert [h.chunk.chunk_id for h in hits] == ["doc:0", "doc:2", "doc:1"]
    assert hits[0].vector_score > 0 and hits[0].bm25_score == 0
    monkeypatch.setattr(config, "VECTOR_WEIGHT", .1)
    monkeypatch.setattr(config, "BM25_WEIGHT", .9)
    first, = r.search("TCP 三次握手", top_k=1)
    assert first.chunk.page == 2 and first.bm25_score == 1


def test_keyword_only_candidate_outside_vector_top20(env):
    r, _ = env
    r.index([chunk(i, f"队列{i}") for i in range(24)] + [chunk(31, "偏离 快速排序复杂度")])
    results = r.search("快速排序复杂度", top_k=50)
    assert len(results) == 21
    lexical, = [x for x in results if x.chunk.page == 32]
    assert lexical.vector_score == 0 and lexical.bm25_score == 1
    assert len(r.search("快速排序复杂度")) == 5


def test_filter_before_both_top20_and_restore_all_metadata(env):
    r, calls = env
    desired = chunk(40, "偏离 页面置换", OS, EXAM)
    noise = [chunk(i, "页面置换") for i in range(30)]
    r.index(noise + [chunk(39, "页面置换", OS), desired, chunk(41, "页面置换", DS, EXAM)])
    assert len(r.search("页面置换", subject=OS)) == 2
    assert len(r.search("页面置换", doc_type=EXAM)) == 2
    calls.clear()
    before, = r.search("页面置换", subject=OS, doc_type=EXAM)
    after, = retriever.HybridRetriever().search("页面置换", subject=OS, doc_type=EXAM)
    assert before.chunk == after.chunk == desired and after.bm25_score == 1
    assert calls == [["页面置换"], ["页面置换"]]


def test_rebuild_replaces_old_rows_and_clears_empty_library(env):
    r, _ = env
    r.index([chunk(0, "栈"), chunk(1, "队列")])
    replacement = chunk(0, "页面置换", OS)
    r.index([replacement])
    results = retriever.HybridRetriever().search("页面置换")
    assert [hit.chunk for hit in results] == [replacement]
    assert results[0].bm25_score == 1
    r.index([])
    assert retriever.HybridRetriever().search("页面置换") == []


def test_duplicate_ids_and_failed_rebuild_preserve_old_snapshot(env, monkeypatch):
    r, calls = env
    item = chunk(1, "栈")
    r.index([item])
    calls.clear()
    with pytest.raises(ValueError):
        r.index([item, item])
    assert not calls

    def fail(texts):
        raise RuntimeError("offline")

    with monkeypatch.context() as m:
        m.setattr(embedder, "embed", fail)
        with pytest.raises(RuntimeError, match="offline"):
            r.index([chunk(3, "队列")])
    assert [x.chunk for x in r.search("栈")] == [item]


def test_explicit_recall_limit_and_independent_channels(env, monkeypatch):
    monkeypatch.setattr(config, "RECALL_K", 2)
    r, _ = env
    r.index([chunk(i, "队列") for i in range(3)]+[chunk(i, "偏离 页面置换") for i in range(3,7)])
    result = r.search("页面置换", top_k=10)
    assert len(result) == 4
    assert sum(h.bm25_score > 0 for h in result) == 2
    assert sum(h.vector_score > 0 for h in result) == 2


def test_all_punctuation_and_no_word_match_do_not_break_bm25(env):
    r, _ = env
    r.index([chunk(0, "。。。")])
    hit, = r.search("TCP")
    assert hit.bm25_score == 0 and hit.vector_score == 1
