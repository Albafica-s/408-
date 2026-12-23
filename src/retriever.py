"""负责人 B：Chroma 余弦检索与 BM25 关键词检索，加权融合重排。"""
import re
from dataclasses import asdict
from heapq import nlargest
from pathlib import Path
from threading import RLock
from uuid import uuid4

from . import config, embedder
from .figure_captions import from_record
from .models import Chunk, DocType, RetrievedChunk, Subject

_INDEX_DIR = Path(__file__).resolve().parents[1] / "data" / "chroma"
_LOCK = RLock()  # Streamlit 的多个会话可能同时查询或重建同一份本地索引。


def _tokens(text: str) -> list[str]:
    import jieba

    # 英文缩写统一大小写，搜索模式同时保留复合词及其子词。
    return [word for word in jieba.cut_for_search(text.casefold()) if word.isalnum()]


def _bm25(chunks):
    from rank_bm25 import BM25Plus

    corpus = [_tokens(c.text) for c in chunks]
    # 正 IDF 在小样本中也能区分命中。去掉固定加分，让无匹配文档得 0。
    return BM25Plus(corpus, delta=0) if any(corpus) else None


def _metadata(chunk):
    meta = asdict(chunk)
    del meta["chunk_id"], meta["text"]
    meta.update(subject=chunk.subject.value, doc_type=chunk.doc_type.value)
    return {k: v for k, v in meta.items() if v is not None}


def _normalize(scores):
    """每路独立缩放至 [0,1]，保留零分，避免单条或同分候选除零。"""
    peak = max(scores.values(), default=0.0)
    return {key: score / peak for key, score in scores.items()} if peak > 0 else {}


class HybridRetriever:
    def __init__(self):
        import chromadb
        from chromadb.config import Settings

        self._client = chromadb.PersistentClient(
            path=str(_INDEX_DIR), settings=Settings(anonymized_telemetry=False)
        )
        self._active = _INDEX_DIR / "current.txt"
        self._collection = None
        self._chunks = []
        self._keywords = None

    def _current(self):
        if not self._active.exists():
            return None
        name = self._active.read_text(encoding="ascii").strip()
        if not re.fullmatch(r"rag408_[0-9a-f]{32}", name):
            raise RuntimeError("本地检索索引标识无效，请检查 data/chroma。")
        return name

    def _restore(self, name):
        # 只读出文本与元数据来还原 BM25。向量留在 Chroma，不重复调用百炼。
        collection = self._client.get_collection(name, embedding_function=None)
        records = collection.get(include=["documents", "metadatas"])
        chunks = []
        for key, text, meta in zip(records["ids"], records["documents"], records["metadatas"]):
            meta["subject"] = Subject(meta["subject"])
            meta["doc_type"] = DocType(meta["doc_type"])
            chunks.append(from_record(chunk_id=key, text=text, **meta))
        self._keywords = _bm25(chunks)
        self._chunks, self._collection = chunks, collection

    def index(self, chunks: list[Chunk]) -> None:
        """全量重建。全部写入成功后再切换，避免失败时留下半份可查的索引。"""
        chunks = list(chunks)
        if len({c.chunk_id for c in chunks}) != len(chunks):
            raise ValueError("片段 ID 重复，无法建立索引。")
        keywords = _bm25(chunks)
        name = "rag408_" + uuid4().hex
        collection = self._client.create_collection(
            name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}}
        )
        try:
            # 限制一次驻留内存的向量数。百炼每批 10 条由 embedder 负责。
            batch_size = min(500, self._client.get_max_batch_size())
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start:start + batch_size]
                texts = [c.text for c in batch]
                collection.add(ids=[c.chunk_id for c in batch], documents=texts,
                               embeddings=embedder.embed(texts),
                               metadatas=[_metadata(c) for c in batch])
            with _LOCK:
                old = self._current()
                marker = self._active.with_name(name + ".tmp")
                marker.write_text(name, encoding="ascii")
                marker.replace(self._active)
                self._collection, self._chunks, self._keywords = collection, chunks, keywords
        except Exception:
            self._client.delete_collection(name)
            raise
        if old:
            self._client.delete_collection(old)

    def search(self, query: str, top_k: int = 5,
               subject: Subject | None = None,
               doc_type: DocType | None = None) -> list[RetrievedChunk]:
        query = query.strip()
        if not query or top_k <= 0:
            return []
        with _LOCK:
            name = self._current()
            if name is None:
                return []
            if self._collection is None or self._collection.name != name:
                self._restore(name)

            # 两路都在指定范围内取前 20，避免热门的其他科目占满候选。
            allowed = {c.chunk_id: i for i, c in enumerate(self._chunks)
                       if (subject is None or c.subject == subject)
                       and (doc_type is None or c.doc_type == doc_type)}
            limit = min(config.RECALL_K, len(allowed))
            if limit <= 0:
                return []
            where = {}
            if subject is not None:
                where["subject"] = subject.value
            if doc_type is not None:
                where["doc_type"] = doc_type.value
            if len(where) > 1:
                where = {"$and": [{k: v} for k, v in where.items()]}

            result = self._collection.query(
                query_embeddings=embedder.embed([query]), n_results=limit,
                where=where or None, include=["distances"],
            )
            # 余弦距离越小越好。转为非负相似度，再与关键词分数分别归一化。
            vector = _normalize({key: max(0.0, 1.0 - distance)
                                 for key, distance in zip(result["ids"][0], result["distances"][0])})
            lexical = {}
            if self._keywords is not None:
                scores = self._keywords.get_scores(_tokens(query))
                best = nlargest(limit, allowed, key=lambda key: scores[allowed[key]])
                lexical = _normalize({k: float(scores[allowed[k]]) for k in best if scores[allowed[k]] > 0})

            hits = []
            for key in vector.keys() | lexical.keys():
                v, b = vector.get(key, 0.0), lexical.get(key, 0.0)
                score = config.VECTOR_WEIGHT * v + config.BM25_WEIGHT * b
                hits.append(RetrievedChunk(self._chunks[allowed[key]], score, v, b))
            hits.sort(key=lambda h: (-h.score, -h.vector_score, h.chunk.chunk_id))
            return hits[:top_k]
