"""图注只随对应的 PDF 入库，普通片段和历史索引保持原有格式。"""
from dataclasses import asdict

from src import app, embedder, qa, retriever
from src.figure_captions import FIGURES, FigureChunk, with_captions
from src.models import Chunk, Document, DocType, Subject


def example():
    name, digest = next(key for key in FIGURES if key[0] == "进程管理.pdf")
    doc = Document("example", name, Subject.OS, DocType.COURSEWARE, page_count=54)
    original = Chunk("example:0", doc.doc_id, "正文", doc.subject, doc.doc_type, 22)
    return doc, digest, [original]


def test_nine_illustrated_pages_only():
    assert len(FIGURES) == 2
    pages = {name: list(items) for (name, _), items in FIGURES.items()}
    assert pages == {"进程管理.pdf": [21], "内存管理.pdf": [19, 24, 34, 37, 38, 44, 51, 81]}
    for figures in FIGURES.values():
        for _, text in figures.values():
            assert 100 <= len(text) <= 200


def test_identity_no_duplicate_or_overwrite():
    doc, digest, original = example()
    assert with_captions(doc, "wrong", original) == original
    result = with_captions(doc, digest, original)
    assert [c.page for c in result] == [21, 22]
    assert result[1] is original[0] and result[0].chunk_id == "example:1"
    assert with_captions(doc, digest, result) == result
    assert app._restore_pages(result) == [(22, "正文")]
    original[0].page = 21
    assert with_captions(doc, digest, original) == original
    original[0].page = 22
    doc.doc_type = DocType.EXAM
    assert with_captions(doc, digest, original) == original


def test_reopen_and_label_edit(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "DB", tmp_path / "library.db")
    doc, digest, original = example()
    chunks = with_captions(doc, digest, original)
    assert app._store_document(doc, chunks, digest)
    assert app.read_chunks(doc.doc_id) == chunks
    app.update_document(doc.doc_id, app.library()[doc.doc_id], "操作系统", "笔记", None)
    restored = app.read_chunks(doc.doc_id)
    assert len(restored) == 2 and restored[0].source == "人工补录"
    assert restored[0].doc_type == DocType.NOTES
    app.update_document(doc.doc_id, app.library()[doc.doc_id], "操作系统", "真题", 2024)
    assert all(not isinstance(c, FigureChunk) for c in app.read_chunks(doc.doc_id))
    app.update_document(doc.doc_id, app.library()[doc.doc_id], "操作系统", "课件", None)
    assert app.read_chunks(doc.doc_id) == chunks


def test_index_restore_and_citation(monkeypatch, tmp_path):
    doc, digest, original = example()
    chunks = with_captions(doc, digest, original)
    monkeypatch.setattr(retriever, "_INDEX_DIR", tmp_path / "chroma")
    monkeypatch.setattr(embedder, "embed", lambda ts: [[1., 0.] for _ in ts])
    retriever.HybridRetriever().index(chunks)
    hit = retriever.HybridRetriever().search("阻塞挂起")[0].chunk
    assert hit == chunks[0]
    assert hit.filename == doc.filename and hit.source == "人工补录"
    assert "source" not in asdict(original[0])
    cite = qa._citation({"id": 1, "quote": "阻塞挂起转为就绪挂起"}, [hit])
    assert cite.snippet in hit.text and cite.filename == doc.filename
    assert cite.source == "人工补录" and cite.page == 21
    assert "人工补录" in app.source_label(cite, cite.filename)
