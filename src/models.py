"""核心数据结构与接口定义。三人共同遵守，改动需三人确认。"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol


class Subject(str, Enum):
    DS = "数据结构"
    CO = "计算机组成原理"
    OS = "操作系统"
    CN = "计算机网络"


class DocType(str, Enum):
    COURSEWARE = "课件"
    NOTES = "笔记"
    EXAM = "真题"


@dataclass
class Document:
    doc_id: str
    filename: str
    subject: Subject
    doc_type: DocType
    year: int | None = None          # 真题年份，非真题为 None
    page_count: int = 0


@dataclass
class Chunk:
    """切分片段。A 产出，B/C 消费，字段不得私自增删。"""
    chunk_id: str                    # f"{doc_id}:{index}"
    doc_id: str
    text: str
    subject: Subject
    doc_type: DocType
    page: int                        # 来源页码，从 1 开始
    chapter: str = ""                # 章节标题，解析不到为空
    year: int | None = None          # 真题年份
    question_no: str = ""            # 真题题号


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float                     # 融合/重排后分数，越大越相关
    vector_score: float = 0.0
    bm25_score: float = 0.0


@dataclass
class Citation:
    filename: str
    page: int
    subject: Subject
    doc_type: DocType
    year: int | None = None
    question_no: str = ""
    snippet: str = ""                # 原文片段（截断展示）


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    grounded: bool = True            # False 表示资料无依据、已拒答


@dataclass
class QuizQuestion:
    stem: str
    options: list[str]               # 选择题选项，简答题为空
    answer: str
    explanation: str
    citation: Citation | None = None


# ---- 模块接口（Protocol，只定签名，实现见各模块） ----

class Parser(Protocol):
    def parse(self, file_path: str, doc: Document) -> list[tuple[int, str]]:
        """返回 [(页码, 该页文本), ...]。负责人 A。"""
        ...


class Chunker(Protocol):
    def split(self, doc: Document, pages: list[tuple[int, str]]) -> list[Chunk]:
        """页文本 -> 片段。负责人 A。"""
        ...


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]:
        """批量向量化。负责人 B。"""
        ...


class Retriever(Protocol):
    def index(self, chunks: list[Chunk]) -> None:
        """建索引（向量+BM25）。负责人 B。"""
        ...

    def search(self, query: str, top_k: int = 5,
               subject: Subject | None = None,
               doc_type: DocType | None = None) -> list[RetrievedChunk]:
        """混合检索+重排。负责人 B。"""
        ...


class QAService(Protocol):
    def answer(self, question: str, subject: Subject | None = None) -> Answer:
        """检索+生成+引用；无依据时 grounded=False。负责人 C。"""
        ...

    def trace_exam(self, keyword: str) -> list[RetrievedChunk]:
        """真题溯源：只检索 doc_type=真题。负责人 C。"""
        ...

    def generate_quiz(self, subject: Subject, chapter: str,
                      count: int = 3) -> list[QuizQuestion]:
        """章节练习生成。负责人 C。"""
        ...

    def summarize(self, subject: Subject, chapter: str) -> Answer:
        """知识点总结：要点摘要+易错点，带引用。负责人 C。"""
        ...

    def analyze_wrong(self, question_text: str) -> Answer:
        """错题归因：对应知识点+同类真题+复习建议，带引用。负责人 C。"""
        ...
