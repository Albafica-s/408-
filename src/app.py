"""408 研习室。项目根目录运行 streamlit run src/app.py。"""
import hashlib
import json
import re
import sqlite3
import sys
import unicodedata
import warnings
from contextlib import closing
from dataclasses import asdict
from datetime import date
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import chunker, parser
from src.config import CHUNK_OVERLAP
from src.figure_captions import FigureChunk, from_record, with_captions
from src.models import DocType, Document, Subject
from src.qa import QAServiceImpl
from src.retriever import HybridRetriever, _LOCK as index_lock

DB = ROOT / "data" / "library.db"
PAGES = ["资料导入与管理", "智能问答", "真题溯源", "练习生成", "知识点总结", "错题归因"]
SUBJECTS = [s.value for s in Subject]
TYPES = [t.value for t in DocType]
ALL = "全部科目"
state = st.session_state


# 资料库只保存文档信息和切分结果。索引可以由这些片段重新建立。
def library():
    if not DB.exists():
        return {}
    with closing(sqlite3.connect(DB)) as db:
        rows = db.execute("SELECT id, metadata, total FROM documents ORDER BY rowid DESC")
        return {key: {**json.loads(meta), "total": n} for key, meta, n in rows}


def _decode_chunks(raw):
    items = json.loads(raw)
    for item in items:
        item["subject"] = Subject(item["subject"])
        item["doc_type"] = DocType(item["doc_type"])
    return [from_record(**item) for item in items]


def read_chunks(doc_id):
    with closing(sqlite3.connect(DB)) as db:
        row = db.execute("SELECT chunks FROM documents WHERE id = ?", (doc_id,)).fetchone()
    return _decode_chunks(row[0]) if row else []


def _restore_pages(chunks):
    """按保存顺序还原正文。同页同题的连续片段才有重叠，题与题之间直接拼接。"""
    pages = {}
    previous = None
    for chunk in chunks:
        # 图注独立保存，不参与原文还原或真题切分。
        if isinstance(chunk, FigureChunk):
            continue
        text = chunk.text
        if (previous and previous.page == chunk.page
                and previous.question_no == chunk.question_no
                and len(text) > CHUNK_OVERLAP
                and previous.text.endswith(text[:CHUNK_OVERLAP])):
            text = text[CHUNK_OVERLAP:]
        pages.setdefault(chunk.page, []).append(text)
        previous = chunk
    return [(page, "".join(parts)) for page, parts in pages.items()]


def _labels(item):
    return item["subject"], item["doc_type"], item["year"]


def _store_document(doc, chunks, file_hash, original=None):
    """在同一事务内检查重复和并发修改，再一起写入标签和片段。"""
    meta = asdict(doc)
    # 原件哈希只用于资料库去重，与可修改的分类、稳定的文档 ID 分开保存。
    meta["file_hash"] = file_hash
    values = (json.dumps(meta, ensure_ascii=False), len(chunks),
              json.dumps([asdict(c) for c in chunks], ensure_ascii=False), doc.doc_id)
    DB.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY, metadata TEXT, total INTEGER, chunks TEXT)""")
        if original is not None:
            row = db.execute("SELECT metadata FROM documents WHERE id = ?", (doc.doc_id,)).fetchone()
            if not row or _labels(json.loads(row[0])) != _labels(original):
                raise ValueError("这份资料已被修改或删除，请刷新后重试。")
        for key, raw in db.execute("SELECT id, metadata FROM documents WHERE id <> ?", (doc.doc_id,)):
            other = json.loads(raw)
            if _labels(other) != _labels(meta):
                continue
            if file_hash and other.get("file_hash"):
                duplicate = file_hash == other["file_hash"]
            else:
                # 旧资料没有单独保存原件哈希，按原页码和已保存的正文比较。
                old = db.execute("SELECT chunks FROM documents WHERE id = ?", (key,)).fetchone()
                duplicate = _restore_pages(_decode_chunks(old[0])) == _restore_pages(chunks)
            if duplicate:
                return False
        if original is None:
            db.execute("INSERT INTO documents (metadata, total, chunks, id) VALUES (?, ?, ?, ?)", values)
        else:
            db.execute("UPDATE documents SET metadata=?, total=?, chunks=? WHERE id=?", values)
    return True


def update_document(key, original, subject, kind, year):
    if kind != DocType.EXAM.value:
        year = None
    elif year is None or not 1980 <= year <= date.today().year + 1:
        raise ValueError("请填写有效的真题年份。")
    doc = Document(key, original["filename"], Subject(subject), DocType(kind),
                   year, original["page_count"])
    chunks = [c for c in read_chunks(key) if not isinstance(c, FigureChunk)]
    if not chunks:
        raise ValueError("未找到资料片段，请刷新资料库。")
    # 只有切换真题身份才改变分题规则。改科目、年份和课件/笔记标签不改变原切点。
    if (doc.doc_type == DocType.EXAM) != (original["doc_type"] == DocType.EXAM.value):
        pages = _restore_pages(chunks)
        chunks = chunker.split(doc, pages)
        if not chunks or _restore_pages(chunks) != pages:
            raise ValueError("重新切分后无法完整还原正文，已保留原资料。")
    else:
        for chunk in chunks:
            chunk.subject, chunk.doc_type, chunk.year = doc.subject, doc.doc_type, doc.year
    chunks = with_captions(doc, original.get("file_hash"), chunks)
    if not _store_document(doc, chunks, original.get("file_hash"), original):
        raise ValueError("相同资料已使用这组科目、类型和年份，修改未保存。")


def save_upload(file, subject, kind, year) -> list[tuple[str, str]]:
    """混合 PDF 可以同时返回保存结果和需要核对的扫描页提示。"""
    # 不使用上传文件名拼接本地路径。同一内容按科目、类型、年份去重。
    name = Path(file.name).name
    suffix = Path(name).suffix.lower()
    if suffix not in {".pdf", ".pptx", ".txt"}:
        return [("warning", "仅支持 PDF、PPTX 或 TXT。")]
    file_hash = hashlib.sha256(file.getbuffer()).hexdigest()
    doc = Document(uuid4().hex, name, Subject(subject), DocType(kind), year)
    with TemporaryDirectory() as folder, warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always", parser.PDFTextWarning)
        path = Path(folder) / ("source" + suffix)
        path.write_bytes(file.getbuffer())
        pages = parser.parse(str(path), doc)
        chunks = with_captions(doc, file_hash, chunker.split(doc, pages))
    alerts = [("warning", str(w.message)) for w in notices
              if issubclass(w.category, parser.PDFTextWarning)]
    if not chunks:
        return alerts or [("warning", "资料内容为空。")]

    if not _store_document(doc, chunks, file_hash):
        return [("info", "相同资料已在库中，已跳过。")]
    saved_pages = len({c.page for c in chunks})
    message = f"原文共 {doc.page_count} 页，已保存其中 {saved_pages} 页的 {len(chunks)} 个片段。"
    figures = [str(c.page) for c in chunks if isinstance(c, FigureChunk)]
    if figures:
        message += f"其中第 {'、'.join(figures)} 页为人工补录图注，未做 OCR。"
    return [("success", message), *alerts]


def _library_version(docs):
    # 修改标签不会改变 doc_id，缓存也要核对科目、类型和年份。
    return {key: _labels(item) for key, item in docs.items()}


class LibrarySearch:
    """旧会话即使还持有服务对象，也不能把过期资料交给问答模块。"""

    def __init__(self, retriever, docs):
        self.retriever = retriever
        self.labels = _library_version(docs)

    def search(self, query, top_k=5, subject=None, doc_type=None):
        with index_lock:
            if self.labels != _library_version(library()):
                return []
            hits = self.retriever.search(query, top_k=top_k, subject=subject, doc_type=doc_type)
        return [
            hit for hit in hits
            if self.labels.get(hit.chunk.doc_id) == (hit.chunk.subject, hit.chunk.doc_type, hit.chunk.year)
        ]


def _index_name():
    """先检查本机索引标识，未建库时不初始化 Chroma。"""
    marker = DB.parent / "chroma" / "current.txt"
    try:
        return marker.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        return None


def _connect_index(engine, docs):
    state.index_version = (_library_version(docs), _index_name())
    state.service = QAServiceImpl(LibrarySearch(engine, docs))


def restore_index(docs):
    """新会话或资料变更时只读本地向量库，校验全部片段后再启用。"""
    try:
        with index_lock:
            name = _index_name()
            version = (_library_version(docs), name)
            if state.get("index_version") == version:
                return
            state.pop("service", None)
            state.index_version = version
            if not docs or name is None:
                return
            engine = HybridRetriever()
            if engine._current() != name:
                return
            # 沿用检索器的恢复逻辑，从 Chroma 原文重建内存中的 BM25。
            engine._restore(name)
            indexed = {c.chunk_id: c for c in engine._chunks}
            if len(indexed) != sum(d["total"] for d in docs.values()):
                return
            for key, item in docs.items():
                chunks = read_chunks(key)
                if len(chunks) != item["total"] or any(indexed.get(c.chunk_id) != c for c in chunks):
                    return
            _connect_index(engine, docs)
    except Exception:
        state.pop("service", None)
        state.pop("index_version", None)
        st.warning("本地索引读取失败。资料仍可预览，请检查索引目录或重建索引。")


def delete_document(key, original):
    """先在事务内删除资料，再按文档 ID 清理向量。同步失败时回滚资料。"""
    with index_lock, closing(sqlite3.connect(DB)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT metadata FROM documents WHERE id = ?", (key,)).fetchone()
        if not row or _labels(json.loads(row[0])) != _labels(original):
            raise ValueError("这份资料已被修改或删除，请刷新后重试。")
        db.execute("DELETE FROM documents WHERE id = ?", (key,))
        if _index_name() is not None:
            engine = HybridRetriever()
            collection = engine._client.get_collection(engine._current(), embedding_function=None)
            where = {"doc_id": key}
            collection.delete(where=where)
            if collection.get(where=where, limit=1, include=[])["ids"]:
                raise RuntimeError("索引中仍有该资料的片段。")


def _confirm_delete(key, original):
    # 在 Streamlit 重绘资料列表之前完成删除，避免显示上一轮的控件和引用。
    try:
        delete_document(key, original)
    except sqlite3.Error:
        state.messages = [("error", "资料删除失败，请检查本地资料库是否可写。")]
    except Exception:
        state.messages = [("error", "删除未完成。请刷新核对资料，检查本地索引后重试。")]
    else:
        state.messages = [("success", "已删除资料并同步本地索引。")]
    # 如果 SQLite 提交或 Chroma 写入中途失败，同样重新核对两端。
    state.pop("service", None)
    state.pop("index_version", None)


def rebuild(docs):
    state.pop("service", None)
    state.pop("index_version", None)
    try:
        # 与删除操作共用检索器的可重入锁，防止旧的重建任务重新写回已删除的片段。
        with st.spinner("正在为资料库建立索引…"), index_lock:
            if _library_version(library()) != _library_version(docs):
                return "warning", "资料库已变化，请刷新后重新建立索引。"
            retriever = HybridRetriever()
            retriever.index([c for key in docs for c in read_chunks(key)])
            _connect_index(retriever, docs)
        return "success", "索引已更新，可以开始提问。"
    except NotImplementedError:
        return "warning", "检索模块尚未实现。资料可预览，模块接入后请重建索引。"
    except Exception:
        return "error", "索引建立失败。资料仍保存在本机，请检查向量服务配置和网络后重试。"


def refresh(messages):
    state.messages = messages
    st.rerun()


def import_files():
    with st.container(border=True):
        st.subheader("导入资料")
        files = st.file_uploader(
            "选择资料文件", type=["pdf", "pptx", "txt"], accept_multiple_files=True,
            key=f"files_{state.upload_id}", label_visibility="collapsed",
        )
        left, right = st.columns(2)
        subject = left.selectbox("科目", SUBJECTS, key="import_subject")
        kind = right.selectbox("资料类型", TYPES, key="import_kind")
        year = None
        if kind == DocType.EXAM.value:
            year = int(st.number_input("真题年份", 1980, date.today().year + 1, date.today().year))
        index = st.checkbox("同时建立索引", value=True, help="取消勾选时仅在本地保存资料。")
        if files and index:
            st.caption("建立索引会将全库文本片段发送至配置的向量服务，可能产生费用。")
        if st.button("导入资料", type="primary", use_container_width=True, disabled=not files):
            messages = []
            with st.spinner("正在解析并切分资料…"):
                for file in files:
                    try:
                        results = save_upload(file, subject, kind, year)
                    except sqlite3.Error:
                        results = [("error", "保存失败，请检查本地资料库权限和可用空间。")]
                    except Exception:
                        results = [("error", "解析失败，请检查文件格式、加密状态或文本编码。")]
                    for level, message in results:
                        messages.append((level, f"{Path(file.name).name}　{message}"))
            saved = any(level == "success" for level, _ in messages)
            if saved and index:
                messages.append(rebuild(library()))
            # 重复文件也从待导入列表移除，避免用户删除后又意外导入。
            if saved or all(level == "info" for level, _ in messages):
                state.upload_id += 1
            refresh(messages)


def _start_edit(key, item):
    state.editing = (key, item)


def _save_edit(key, original):
    subject = state["subject_" + key]
    kind = state["kind_" + key]
    year = state.get("year_" + key) if kind == DocType.EXAM.value else None
    try:
        update_document(key, original, subject, kind, year)
    except ValueError as exc:
        state.messages = [("warning", str(exc))]
    except sqlite3.Error:
        state.messages = [("error", "资料修改失败，请检查资料库是否可写。")]
    else:
        state.pop("editing", None)
        label = f"{subject} · {kind}" + (f" · {year} 年" if year else "")
        state.messages = [("success", f"已更新《{original['filename']}》为 {label}。请重建索引后再提问。")]


def edit_document(key, original):
    st.markdown("**修改资料信息**")
    left, right = st.columns(2)
    subject = left.selectbox("资料科目", SUBJECTS, index=SUBJECTS.index(original["subject"]),
                             key="subject_" + key)
    kind = right.selectbox("修改资料类型", TYPES, index=TYPES.index(original["doc_type"]),
                           key="kind_" + key)
    year = None
    if kind == DocType.EXAM.value:
        year = int(st.number_input("考试年份", 1980, date.today().year + 1,
                                   original["year"] or date.today().year, key="year_" + key))
    if kind == DocType.EXAM.value and original["doc_type"] != kind:
        st.caption("保存后将按原页识别题号并重新切分。")
    elif kind != DocType.EXAM.value and original["doc_type"] == DocType.EXAM.value:
        st.caption("保存后将清除年份和题号，并按原页重新切分。")
    st.caption("保存后需重建索引。已有对话保留当时的引用信息。")
    save, cancel = st.columns(2)
    unchanged = (subject, kind, year) == _labels(original)
    save.button("保存修改", key="save_" + key, type="primary", disabled=unchanged,
                use_container_width=True, on_click=_save_edit, args=(key, original))
    cancel.button("取消", key="cancel_" + key, use_container_width=True,
                  on_click=state.pop, args=("editing", None))


def show_document(key, item):
    year = f" · {item['year']} 年" if item["year"] else ""
    with st.container(border=True):
        detail, preview, edit, remove = st.columns([5, 2, 1.7, 1.8])
        detail.markdown(f"<b>{escape(item['filename'])}</b>", unsafe_allow_html=True)
        detail.caption(f"{item['subject']} · {item['doc_type']}{year} · "
                       f"{item['page_count']} 页 · {item['total']} 个片段")
        edit.button("修改信息", key="edit_" + key, use_container_width=True,
                    on_click=_start_edit, args=(key, item))
        with remove.popover("删除资料", use_container_width=True):
            st.write("确认删除这份资料？将同步移除本地片段和索引记录，并清空当前对话。")
            st.button("确认删除", key="delete_" + key, on_click=_confirm_delete, args=(key, item))
        if state.get("editing") and state.editing[0] == key:
            edit_document(key, state.editing[1])
        # 仅按需读取用户选中的文档，避免每次刷新加载全库正文。
        if preview.checkbox("预览原文片段", key="view_" + key):
            chunks = read_chunks(key)
            term = st.text_input("查找片段", key="find_" + key, placeholder="输入关键词筛选").strip()
            matches = [c for c in chunks if term.casefold() in c.text.casefold()]
            if matches:
                chosen = st.selectbox(
                    "选择片段", range(len(matches)), key="chunk_" + key,
                    format_func=lambda i: f"第 {matches[i].page} 页 · 片段 {i+1} / {len(matches)}",
                )
                chunk = matches[chosen]
                if isinstance(chunk, FigureChunk):
                    st.caption(f"{chunk.source}图注 · {chunk.filename} · 第 {chunk.page} 页")
                if chunk.chapter or chunk.question_no:
                    st.caption("　".join(filter(None, [chunk.chapter, question_label(chunk.question_no)])))
                plain(chunk.text)
            else:
                st.info("当前资料没有匹配的片段。")


def materials(docs):
    import_files()
    st.subheader("我的资料库")
    if not docs:
        st.markdown(EMPTY_LIBRARY, unsafe_allow_html=True)
        return
    left, middle, right = st.columns([2, 2, 1])
    subject = left.selectbox("筛选科目", [ALL, *SUBJECTS], label_visibility="collapsed")
    term = middle.text_input("搜索文件名", placeholder="搜索文件名", label_visibility="collapsed")
    if right.button("重建索引", use_container_width=True, help="重新处理库中所有资料，可能产生向量服务费用。"):
        refresh([rebuild(docs)])
    visible = {k: d for k, d in docs.items() if (subject == ALL or d["subject"] == subject)
               and term.strip().casefold() in d["filename"].casefold()}
    if state.get("editing") and state.editing[0] not in visible:
        state.pop("editing")
    if not visible:
        st.info("没有匹配的资料，请调整科目或文件名。")
    for key, item in visible.items():
        show_document(key, item)


def plain(text):
    # 文件内容按原文展示，不让上传的 Markdown 或 HTML 改变页面。
    st.markdown(f'<div class="excerpt">{escape(text)}</div>', unsafe_allow_html=True)


def question_label(number):
    if number == "未识别":
        return "题号未识别"
    return f"第 {number} 题" if number else ""


def source_label(source, filename):
    fields = [filename, f"第 {source.page} 页", source.subject.value, source.doc_type.value,
              f"{source.year} 年" if source.year else "", question_label(source.question_no),
              getattr(source, "source", "")]
    return " · ".join(filter(None, fields))


def show_answer(answer):
    if not answer.grounded:
        st.warning("当前资料没有足够依据，无法给出可靠回答。请补充资料或调整问题。")
        return
    st.markdown(answer.text)
    for i, cite in enumerate(answer.citations, 1):
        with st.expander(f"引用 {i}　{source_label(cite, cite.filename)}"):
            plain(cite.snippet or "该引用未提供原文摘录。")


def history_markdown():
    lines = ["# 408 复习问答记录"]
    for question, scope, answer in state.history:
        lines += [f"## {question}", f"科目：{scope}"]
        if not answer.grounded:
            lines.append("资料依据不足，无法回答。")
            continue
        lines.append(answer.text)
        for cite in answer.citations:
            lines.append(f"- {source_label(cite, cite.filename)}\n  > {cite.snippet}")
    return "\n\n".join(lines)


def invoke(method, *args):
    """只处理交互和异常。检索、生成和拒答交给组员提供的服务。"""
    try:
        with st.spinner("正在查阅资料…"):
            return method(*args)
    except NotImplementedError:
        st.warning("该服务尚未接入，暂时无法返回结果。")
    except Exception:
        st.error("服务调用失败，请检查模型配置与网络后重试。")


def chat(docs):
    scope = st.selectbox("提问范围", [ALL, *SUBJECTS])
    subject = None if scope == ALL else Subject(scope)
    if state.history:
        left, right = st.columns(2)
        left.download_button("导出 Markdown", history_markdown(), "408-问答记录.md", "text/markdown")
        if right.button("清空对话"):
            state.history = []
            st.rerun()
    else:
        st.caption("试着问「栈和队列有什么区别？」回答下方可展开引用，核对原文页码。")
    for question, label, answer in state.history:
        with st.chat_message("user"):
            st.caption(label)
            plain(question)
        with st.chat_message("assistant"):
            show_answer(answer)
    question = st.chat_input("输入与资料有关的问题")
    if question and question.strip():
        if subject and not any(d["subject"] == scope for d in docs.values()):
            st.warning("该科目还没有资料，请切换科目或先导入资料。")
            return
        answer = invoke(state.service.answer, question.strip(), subject)
        if answer is not None:
            state.history.append((question.strip(), scope, answer))
            st.rerun()


def exam_kind(text):
    """只依据题面识别题型，不用题号推断，以兼容节选和自编题。"""
    text = unicodedata.normalize("NFKC", text)
    explicit = re.search(r"单项选择题|多项选择题|单选题|多选题|选择题|综合应用题|综合题|简答题|计算题|填空题|判断题", text[:50])
    if explicit:
        return explicit[0]
    options = re.findall(r"(?<![A-Za-z])([A-D])\s*[.、)]", text)
    if "ABCD" in "".join(options):
        return "选择题"
    if re.search(r"(?m)^\s*\(?1[)．、.](?!\d)", text) and re.search(r"(?m)^\s*\(?2[)．、.](?!\d)", text):
        return "综合题"
    return "题型未识别"


def trace(docs):
    if not any(d["doc_type"] == DocType.EXAM.value for d in docs.values()):
        st.info("请先导入真题，并标注考试年份。")
        return
    with st.form("trace"):
        keyword = st.text_input("知识点或关键词", placeholder="例如：页面置换")
        if st.form_submit_button("查找真题", type="primary"):
            state.pop("hits", None)
            if keyword.strip():
                state.hits = invoke(state.service.trace_exam, keyword.strip())
            else:
                st.warning("请输入要查找的知识点。")
    if state.get("hits") is not None:
        if not state.hits:
            st.info("未找到相关真题，请尝试其他关键词。")
        papers = {}
        for hit in state.hits:
            c = hit.chunk
            if c.doc_id in docs and c.doc_type == DocType.EXAM:
                # 同一题的选项可能在下一页。只合并题型判断所需的文本，展示仍用命中片段和原页码。
                if c.doc_id not in papers:
                    questions = {}
                    for part in read_chunks(c.doc_id):
                        questions.setdefault(part.question_no, []).append(part.text)
                    papers[c.doc_id] = {n: exam_kind("\n".join(parts)) for n, parts in questions.items()}
                kind = papers[c.doc_id].get(c.question_no, "题型未识别")
                label = source_label(c, docs[c.doc_id]["filename"])
                with st.expander(f"{label} · {kind}", expanded=True):
                    plain(c.text)


def study(docs, quiz):
    key = "quiz" if quiz else "summary"
    with st.form(key + "_form"):
        scope = st.selectbox("选择科目", [s for s in SUBJECTS if any(d["subject"] == s for d in docs.values())])
        chapter = st.text_input("章节或知识点", placeholder="例如：线性表")
        if quiz:
            count = st.number_input("题目数量", 1, 10, 3)
        if st.form_submit_button("生成练习" if quiz else "生成总结", type="primary"):
            state.pop(key, None)
            if not chapter.strip():
                st.warning("请填写章节或知识点。")
            elif quiz:
                state.quiz = invoke(state.service.generate_quiz, Subject(scope), chapter.strip(), int(count))
            else:
                state.summary = invoke(state.service.summarize, Subject(scope), chapter.strip())
    if state.get(key) is None:
        return
    if not quiz:
        show_answer(state.summary)
        return
    if not state.quiz:
        st.info("资料不足，未生成练习。请调整章节或补充资料。")
    for i, q in enumerate(state.quiz, 1):
        st.subheader(f"第 {i} 题")
        plain(q.stem)
        for option in q.options:
            plain(option)
        with st.expander("查看答案与解析"):
            st.markdown(f"**答案**　{q.answer}")
            st.markdown(q.explanation)
            if q.citation:
                st.caption(source_label(q.citation, q.citation.filename))
                plain(q.citation.snippet)
            else:
                st.caption("未提供出处。")


def review():
    with st.form("review"):
        text = st.text_area("题干与作答过程", placeholder="粘贴错题、你的答案和解题思路…", height=170)
        if st.form_submit_button("分析错因", type="primary"):
            state.pop("analysis", None)
            if text.strip():
                state.analysis = invoke(state.service.analyze_wrong, text.strip())
            else:
                st.warning("请先输入错题内容。")
    if state.get("analysis") is not None:
        show_answer(state.analysis)


STYLE = """
<style>
:root {--blue:#2857ce; --ink:#162949; --muted:#627491;}
.block-container {max-width:1040px; padding:3.5rem 4vw 5rem}
/* 侧栏在两种主题中都用浅底，导航文字和图标必须一起指定前景色。 */
[data-testid=stSidebar] {
    --nav-ink:#1a2b4a; color:var(--nav-ink); background:#f3f6fc; border-right:1px solid #e4ebf6}
[data-testid=stSidebar] [data-testid=stSidebarCollapseButton] button {color:var(--nav-ink)}
[data-testid=stSidebar] > div:first-child {padding-top:1rem}
[data-testid=stSidebar] [role=radiogroup] {gap:5px}
[data-testid=stSidebar] [role=radiogroup] label {
    width:100%; margin:0; padding:12px 16px; border-radius:9px; color:var(--nav-ink)}
/* Streamlit 在内部 Markdown 段落上也设置主题色，仅修改 label 不会生效。 */
[data-testid=stSidebar] [role=radiogroup] label :is(div,span,p) {
    color:inherit; font-weight:inherit}
[data-testid=stSidebar] [role=radiogroup] label:hover {background:#e7edf9}
[data-testid=stSidebar] [role=radiogroup] label:has(input:checked) {
    color:var(--nav-ink); background:#dee8ff; font-weight:700}
[data-testid=stSidebar] [role=radiogroup] label:focus-within {outline:2px solid var(--blue)}
[data-testid=stSidebar] [role=radiogroup] label > div:first-child {display:none}
[data-testid=stSidebar] [role=radiogroup] label::before {
    content:""; width:19px; height:19px; margin-right:6px; background:currentColor;
    mask:var(--icon) center / contain no-repeat}
.brand {display:flex; gap:11px; align-items:center; color:var(--ink);
    font-size:23px; font-weight:760; padding:0 10px 24px}
.shelf {border-top:1px solid #dbe3f2; padding:22px 14px; margin-top:20px;
    color:#596d8d; font-size:14px; line-height:2.2}
.shelf b {font-size:16px; color:var(--ink)}
.shelf span {float:right; font-weight:600}
.shelf i {display:inline-block; width:8px; height:8px; margin-right:10px; border-radius:2px}
h1 {font-size:30px; padding:.2rem 0 .35rem}
h3 {font-size:19px; padding:.35rem 0 .75rem}
h1,h3,.brand {font-family:"Microsoft YaHei",sans-serif; letter-spacing:.01em}
[data-testid=stVerticalBlockBorderWrapper] > div:first-child {border-radius:14px}
[data-testid=stFileUploaderDropzone] {background:#f5f8ff; border:1.5px dashed #a9bfe9;
    border-radius:12px; padding:1.55rem; color:#324c77}
[data-testid=stFileUploaderDropzone] svg {color:var(--blue)}
[data-testid=stFileUploaderDropzone] small {color:#415578}
[data-testid=stFileUploaderDropzone] button {
    color:#1a2b4a; background:#fff; border-color:#829ac6}
[data-testid=stFileUploaderDropzone] button:hover {background:#dee8ff; color:#1a2b4a}
[data-testid=stFileUploaderDropzoneInstructions] > div > span,
[data-testid=stFileUploaderDropzone] button {font-size:0}
[data-testid=stFileUploaderDropzoneInstructions] > div > span::after {
    content:"拖放文件到此处，支持批量导入"; font-size:15px}
[data-testid=stFileUploaderDropzone] button::after {content:"选择文件"; font-size:15px}
[data-testid=stCheckbox] label:has(input:checked)>span:first-child {
    background-color:var(--blue); border-color:var(--blue)}
[data-testid=stDecoration] {background:var(--blue)}
[data-testid=stAppViewContainer] button[kind=primary]:disabled {
    background:#e6edfd; color:#607498; border-color:#e6edfd}
button[kind=primary],button[kind=primaryFormSubmit] {
    background:var(--blue); border-color:var(--blue); min-height:43px}
button[kind=primary]:hover,button[kind=primaryFormSubmit]:hover {background:#1943af; color:white}
.excerpt {white-space:pre-wrap; overflow-wrap:anywhere; line-height:1.8}
.empty-library {display:flex; gap:20px; justify-content:center; align-items:center;
    padding:30px 12px; background:#f7f9fd; border-radius:14px; color:var(--muted); font-size:14px}
.empty-library b {display:block; font-size:17px; color:var(--ink); margin-bottom:5px}
@media(max-width:640px) {
    .block-container {padding:4rem 1.1rem}
    .empty-library {gap:10px}
    [data-testid=stFileUploaderDropzone] {padding:12px}
}
</style>
"""

# 导航图标与六个入口同序，纯内联矢量图，无需访问外部字体或图片服务。
ICONS = [
    "M3 5h7l2 3h9v12H3z M3 11h18",
    "M3 4h18v13H9l-5 4v-4H3z M8 9h8 M8 12h5",
    "M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0 M15 15l6 6 M7 10h6 M10 7v6",
    "M15 5l4 4 M4 20l5-1L21 7l-4-4L5 15z M13 20h8",
    "M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14",
    "M5 3h14v18H5z M9 8l6 6 M15 8l-6 6 M9 17h6",
]

BRAND = """
<div class="brand">
<svg width="40" height="40" viewBox="0 0 40 40" aria-hidden="true">
<rect width="40" height="40" rx="11" fill="#2857ce"/>
<path d="M8 11q7-1 11 3v17q-4-4-11-3zM32 11q-7-1-11 3v17q4-4 11-3z" fill="white"/>
<path d="M25 8h5v11l-2.5-2-2.5 2z" fill="#ffbb44"/>
</svg>408 研习室</div>
"""
EMPTY_LIBRARY = """
<div class="empty-library">
<svg width="92" height="76" viewBox="0 0 92 76" aria-hidden="true">
<path d="M10 64h72" stroke="#b7c9e6" stroke-width="3" stroke-linecap="round"/>
<rect x="18" y="21" width="14" height="42" rx="3" fill="#7f9fed"/>
<rect x="33" y="12" width="17" height="51" rx="3" fill="#2857ce"/>
<path d="M21 30h8m-8 5h8m8-13h9m-9 32h9" stroke="white" stroke-width="2"/>
<g transform="rotate(-19 64 63)"><rect x="62" y="19" width="14" height="44" rx="3" fill="#f4b649"/>
<path d="M65 27h8m-8 27h8" stroke="white" stroke-width="2"/></g>
</svg><div><b>还没有资料</b>导入第一份课件、笔记或真题，在这里查阅原文。</div></div>
"""


def sidebar(docs):
    with st.sidebar:
        st.markdown(BRAND, unsafe_allow_html=True)
        rules = []
        for i, path in enumerate(ICONS, 1):
            svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' "
                   f"fill='none' stroke='black' stroke-width='1.8' stroke-linejoin='round' "
                   f"stroke-linecap='round'><path d='{path}'/></svg>")
            rules.append(f"""[data-testid=stSidebar] label:nth-child({i}) {{
                --icon:url("data:image/svg+xml,{svg}")}}""")
        st.markdown("<style>" + "".join(rules) + "</style>", unsafe_allow_html=True)
        page = st.radio("功能", PAGES, label_visibility="collapsed", key="nav")
        rows = []
        for s, color in zip(SUBJECTS, ["#416bdb", "#edac3b", "#21a38d", "#876bd2"]):
            count = sum(d["subject"] == s for d in docs.values())
            rows.append(f'<div><i style="background:{color}"></i>{s}<span>{count}</span></div>')
        st.markdown(f'<div class="shelf"><b>科目资料<span>{len(docs)} 份</span></b>'
                    + "".join(rows) + "</div>", unsafe_allow_html=True)
        return page


def main():
    st.set_page_config(page_title="408 研习室 · 复习问答与练习", page_icon="📚", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    state.setdefault("upload_id", 0)
    state.setdefault("history", [])
    try:
        docs = library()
    except sqlite3.Error:
        st.error("暂时无法打开资料库，请检查 data/library.db 的访问权限。")
        return

    # Streamlit 每次操作都会重跑脚本。资料变更后，不能继续使用旧索引或旧题目。
    version = _library_version(docs)
    restore_index(docs)
    if state.get("library_version") != version:
        if state.get("library_version", {}).keys() - docs.keys():
            state.history = []
        for key in ("hits", "quiz", "summary", "analysis", "editing"):
            state.pop(key, None)
        state.library_version = version

    page = sidebar(docs)
    if page != PAGES[0]:
        state.pop("editing", None)
    st.title(page)
    if page == PAGES[0]:
        status = "本机会保存解析后的文字与页码，上传原件仅用于本次解析。"
        if docs:
            total = sum(d["total"] for d in docs.values())
            ready = "索引已就绪" if state.get("service") else "索引缺失或与资料不一致，请重建索引"
            status = f"已保存 {len(docs)} 份资料，共 {total} 个片段。{ready}。"
        st.caption(status)
    with st.container():
        for level, message in state.pop("messages", []):
            getattr(st, level)(message)
    if page == PAGES[0]:
        materials(docs)
    elif not docs or not state.get("service"):
        if not docs:
            st.info("资料库还是空的，请先导入课件、笔记或真题，再使用此功能。")
        else:
            st.info("当前资料没有匹配的索引。请到资料库重建索引后再试。")
        st.button("前往资料库", type="primary", on_click=go_to_library)
    elif page == PAGES[1]:
        chat(docs)
    elif page == PAGES[2]:
        trace(docs)
    elif page in PAGES[3:5]:
        study(docs, quiz=page == PAGES[3])
    else:
        review()


def go_to_library():
    state.nav = PAGES[0]


if __name__ == "__main__":
    main()
