"""Streamlit 界面回归测试。真实执行解析、切分及 SQLite 读写，外部服务离线替代。"""
import json
import sqlite3
from contextlib import closing
from io import BytesIO
from pathlib import Path
from shutil import copyfile
from unittest.mock import Mock, patch

import pymupdf
import pytest
import streamlit as st
from streamlit.delta_generator import DeltaGenerator
from streamlit.testing.v1 import AppTest

from src import qa, retriever
from src.models import (
    Answer, Citation, QAService, QuizQuestion, RetrievedChunk, Retriever, Subject,
)


@pytest.fixture
def services(monkeypatch):
    # 在 app.py 导入类之前替换构造函数，避免初始化真实的向量库和模型客户端。
    index = Mock(spec=Retriever)
    service = Mock(spec=QAService)
    monkeypatch.setattr(retriever, "HybridRetriever", lambda: index)
    monkeypatch.setattr(qa, "QAServiceImpl", lambda backend: service)
    return index, service


@pytest.fixture
def app_path(tmp_path, monkeypatch, services):
    # 应用按 __file__ 决定资料库位置，复制入口使所有会话只访问本用例的临时目录。
    path = tmp_path / "src" / "app.py"
    path.parent.mkdir()
    copyfile(Path(__file__).resolve().parents[1] / "src" / "app.py", path)
    monkeypatch.syspath_prepend(str(tmp_path))
    return path


@pytest.fixture
def app(app_path):
    return run(AppTest.from_file(str(app_path), default_timeout=15))


def run(app):
    app.run()
    assert not app.exception, [exc.message for exc in app.exception]
    return app


def widget(widgets, label):
    matches = [w for w in widgets if w.label == label]
    assert len(matches) == 1, f"找不到唯一控件：{label}"
    return matches[0]


def click(app, label):
    button = widget(app.button, label)
    assert not button.disabled
    button.click()
    run(app)


def select(app, label, value):
    widget(app.selectbox, label).select(value)
    run(app)


def navigate(app, page):
    app.sidebar.radio[0].set_value(page)
    run(app)
    assert app.title[0].value == page


def upload(app, *files):
    # Streamlit 1.36 的 AppTest 不提供文件选择操作，只替代文件输入，实际点击导入。
    uploads = []
    for name, data in files:
        file = BytesIO(data)
        file.name = name
        uploads.append(file)
    with patch.object(st, "file_uploader", return_value=uploads):
        run(app)
        click(app, "导入资料")


def records(tmp_path):
    path = tmp_path / "data" / "library.db"
    if not path.exists():
        return []
    with closing(sqlite3.connect(path)) as db:
        rows = db.execute("SELECT metadata, total, chunks FROM documents ORDER BY rowid")
        return [(json.loads(meta), count, json.loads(chunks)) for meta, count, chunks in rows]


NOTE = ("数据结构.txt", "栈是后进先出结构。\n\n队列先进先出。".encode())


def test_empty_library_guides_all_pages_to_import(app):
    assert len(app.get("file_uploader")) == 1
    assert widget(app.button, "导入资料").disabled
    for page in ("智能问答", "真题溯源", "练习生成", "知识点总结", "错题归因"):
        navigate(app, page)
        assert "先导入" in app.info[0].value
    click(app, "前往资料库")
    assert len(app.get("file_uploader")) == 1


def test_batch_keeps_valid_files_and_reports_scan_pages(app, tmp_path, mixed_pdf):
    widget(app.checkbox, "同时建立索引").uncheck()
    upload(app, (mixed_pdf.name, mixed_pdf.read_bytes()), ("坏文件.pdf", b"broken"),
           NOTE, ("空白.txt", b""))
    assert len(app.success) == 2
    assert any("混合课件.pdf" in w.value and "2–3、5" in w.value and "OCR" in w.value
               for w in app.warning)
    assert any("空白.txt" in w.value for w in app.warning)
    assert len(app.error) == 1 and "坏文件.pdf" in app.error[0].value
    saved = records(tmp_path)
    assert len(saved) == 2
    meta, count, chunks = next(row for row in saved if row[0]["filename"] == mixed_pdf.name)
    assert (meta["page_count"], count) == (6, 2)
    assert [c["page"] for c in chunks] == [1, 6]
    navigate(app, "智能问答")
    assert "重建索引" in app.info[0].value


def test_scanned_headers_do_not_create_a_document(app, tmp_path, mixed_pdf):
    with pymupdf.open(mixed_pdf) as pdf:
        pdf.select([1, 2])  # 只保留有重复页眉、页码的扫描图片页。
        upload(app, ("扫描件.pdf", pdf.tobytes()))
    assert any("扫描件.pdf" in w.value and "OCR" in w.value for w in app.warning)
    assert not app.success and records(tmp_path) == []


def test_preview_filter_deduplicate_and_delete(app, tmp_path):
    upload(app, NOTE)
    upload(app, ("换名.txt", NOTE[1]))
    assert "已跳过" in app.info[0].value
    assert len(records(tmp_path)) == 1
    select(app, "筛选科目", "操作系统")
    assert "没有匹配" in app.info[0].value
    select(app, "筛选科目", "数据结构")
    widget(app.text_input, "搜索文件名").input("网络")
    run(app)
    assert "没有匹配" in app.info[0].value
    widget(app.text_input, "搜索文件名").input("数据")
    run(app)
    widget(app.checkbox, "预览原文片段").check()
    run(app)
    widget(app.text_input, "查找片段").input("队列")
    run(app)
    assert any("队列先进先出" in m.value for m in app.markdown)
    assert "第 2 页" in widget(app.selectbox, "选择片段").options[0]
    click(app, "确认删除")
    assert records(tmp_path) == []
    navigate(app, "智能问答")
    assert not app.chat_input and "先导入" in app.info[0].value


def test_edit_cancel_resegment_and_reopen(app, app_path, tmp_path):
    # 长题会被切成多片，下一页为空，第三页先续题再开始新题。
    text = "41. 建立二叉树。\n1) 写出遍历序列。\n" + "叶节点。" * 246 + "\n42. 求高度。\f\f续上题\n43. 分析复杂度。"
    upload(app, ("真题.txt", text.encode()))
    before = records(tmp_path)
    click(app, "修改信息")
    assert widget(app.button, "保存修改").disabled
    select(app, "资料科目", "操作系统")
    click(app, "取消")
    assert records(tmp_path) == before
    click(app, "修改信息")
    assert widget(app.selectbox, "资料科目").value == "数据结构"
    select(app, "资料科目", "计算机网络")
    select(app, "修改资料类型", "真题")
    widget(app.number_input, "考试年份").set_value(2024)
    run(app)
    click(app, "保存修改")
    (meta, total, chunks), = records(tmp_path)
    assert meta["doc_id"] == before[0][0]["doc_id"]
    assert meta["page_count"] == 3 and total == len(chunks)
    assert [(c["page"], c["question_no"]) for c in chunks] == [
        (1, "41"), (1, "41"), (1, "42"), (3, "42"), (3, "43")
    ]
    assert all(c["subject"] == "计算机网络" and c["year"] == 2024 for c in chunks)
    navigate(app, "智能问答")
    assert not app.chat_input and "重建索引" in app.info[0].value

    reopened = run(AppTest.from_file(str(app_path), default_timeout=15))
    click(reopened, "修改信息")
    assert widget(reopened.number_input, "考试年份").value == 2024
    select(reopened, "修改资料类型", "笔记")
    assert not reopened.number_input
    click(reopened, "保存修改")
    (meta, _, notes), = records(tmp_path)
    assert meta["year"] is None and meta["doc_type"] == "笔记"
    assert all(c["year"] is None and c["question_no"] == "" for c in notes)
    assert [c["text"] for c in notes] == [c["text"] for c in before[0][2]]


def test_duplicate_edit_leaves_both_documents_unchanged(app, tmp_path):
    upload(app, NOTE)
    select(app, "科目", "操作系统")
    upload(app, NOTE)
    before = records(tmp_path)
    assert len(before) == 2
    select(app, "筛选科目", "操作系统")
    click(app, "修改信息")
    select(app, "资料科目", "数据结构")
    click(app, "保存修改")
    assert "修改未保存" in app.warning[0].value
    assert records(tmp_path) == before


def test_stale_editor_cannot_overwrite_another_session(app, app_path, tmp_path):
    upload(app, NOTE)
    other = run(AppTest.from_file(str(app_path), default_timeout=15))
    click(other, "修改信息")
    select(other, "资料科目", "操作系统")
    click(app, "修改信息")
    select(app, "资料科目", "计算机网络")
    click(app, "保存修改")
    click(other, "保存修改")
    assert "刷新" in other.warning[0].value
    (meta, _, chunks), = records(tmp_path)
    assert meta["subject"] == "计算机网络"
    assert all(c["subject"] == "计算机网络" for c in chunks)


def test_index_failure_preserves_import_and_can_retry(app, services, tmp_path):
    index, _ = services
    index.index.side_effect = [NotImplementedError(), RuntimeError("private details"), None]
    upload(app, NOTE)
    assert "检索模块" in app.warning[0].value
    click(app, "重建索引")
    assert "索引建立失败" in app.error[0].value
    assert "private details" not in app.error[0].value
    assert len(records(tmp_path)) == 1
    click(app, "重建索引")
    navigate(app, "智能问答")
    assert len(app.chat_input) == 1


@pytest.fixture
def exam_app(app, services):
    """用真实导入得到的片段提供模拟检索结果，避免调用外部 API。"""
    index, service = services
    select(app, "资料类型", "真题")
    widget(app.number_input, "真题年份").set_value(2024)
    upload(app, ("真题.txt", "\f41. 栈的出栈顺序是什么？".encode()))
    chunk, = index.index.call_args.args[0]
    cite = Citation("真题.txt", chunk.page, chunk.subject, chunk.doc_type,
                    chunk.year, chunk.question_no, chunk.text)
    # 仅在页面正确传递问题、科目和章节时返回样例，避免参数传错仍然通过。
    def answer(question, subject=None):
        if question == "栈的顺序？" and subject == Subject.DS:
            return Answer("后进先出", [cite])
        return Answer("不应显示的内容", grounded=False)

    def exercises(subject, chapter, count):
        if subject != Subject.DS or chapter != "栈":
            return []
        return [
            QuizQuestion(f"练习题{i}", ["A 先进先出", "B 后进先出"], "B", "从栈顶取元素", cite)
            for i in range(1, count + 1)
        ]

    service.trace_exam.side_effect = lambda word: [RetrievedChunk(chunk, 0.9)] if word == "栈" else []
    service.answer.side_effect = answer
    service.summarize.return_value = Answer("知识点总结内容", [cite])
    service.analyze_wrong.return_value = Answer("错因分析内容", [cite])
    service.generate_quiz.side_effect = exercises
    return app


def test_chat_scope_references_refusal_and_markdown(exam_app, monkeypatch):
    app = exam_app
    downloads = []
    # AppTest 不提供下载文件的操作，记录真实下载按钮收到的内容，同时保留按钮渲染。
    original = DeltaGenerator.download_button

    def capture(self, label, data, *args, **kwargs):
        downloads.append(data)
        return original(self, label, data, *args, **kwargs)

    monkeypatch.setattr(DeltaGenerator, "download_button", capture)
    navigate(app, "智能问答")
    select(app, "提问范围", "操作系统")
    app.chat_input[0].set_value("缺页中断")
    run(app)
    assert "没有资料" in app.warning[0].value and not app.chat_message
    select(app, "提问范围", "数据结构")
    app.chat_input[0].set_value("栈的顺序？")
    run(app)
    assert any(m.value == "后进先出" for m in app.markdown)
    assert len(app.expander) == 1
    assert "真题.txt" in app.expander[0].label and "第 2 页" in app.expander[0].label
    assert any("41. 栈的出栈顺序是什么" in m.value for m in app.expander[0].markdown)
    app.chat_input[0].set_value("资料外问题")
    run(app)
    assert "没有足够依据" in app.warning[0].value
    assert all("不应显示的内容" not in m.value for m in app.markdown)
    assert len(app.get("download_button")) == 1
    markdown = downloads[-1]
    for part in ("栈的顺序？", "数据结构", "后进先出", "真题.txt", "第 2 页",
                 "2024 年", "第 41 题", "资料外问题", "资料依据不足"):
        assert part in markdown
    assert "不应显示的内容" not in markdown
    navigate(app, "真题溯源")
    navigate(app, "智能问答")
    assert len(app.chat_message) == 4
    click(app, "清空对话")
    assert not app.chat_message and not app.get("download_button")


def test_exam_trace_and_generated_exercises(exam_app):
    app = exam_app
    navigate(app, "真题溯源")
    widget(app.text_input, "知识点或关键词").input("栈")
    click(app, "查找真题")
    assert len(app.expander) == 1
    assert all(label in app.expander[0].label for label in ("真题.txt", "第 2 页", "2024 年", "第 41 题"))
    assert any("栈的出栈顺序" in m.value for m in app.expander[0].markdown)
    widget(app.text_input, "知识点或关键词").input("未收录")
    click(app, "查找真题")
    assert "未找到" in app.info[0].value and not app.expander
    navigate(app, "练习生成")
    click(app, "生成练习")
    assert "章节" in app.warning[0].value and not app.expander
    widget(app.text_input, "章节或知识点").input("栈")
    click(app, "生成练习")
    assert len(app.expander) == 3
    for i, panel in enumerate(app.expander, 1):
        assert any(f"练习题{i}" in m.value for m in app.markdown)
        assert any("答案" in m.value and "B" in m.value for m in panel.markdown)
        assert any("从栈顶取元素" in m.value for m in panel.markdown)
        assert "真题.txt" in panel.caption[0].value and "第 2 页" in panel.caption[0].value
    widget(app.number_input, "题目数量").set_value(1)
    click(app, "生成练习")
    assert len(app.expander) == 1


def test_year_only_edit_preserves_question_and_invalidates_results(exam_app, tmp_path):
    app = exam_app
    navigate(app, "真题溯源")
    widget(app.text_input, "知识点或关键词").input("栈")
    click(app, "查找真题")
    assert "2024 年" in app.expander[0].label
    navigate(app, "资料导入与管理")
    click(app, "修改信息")
    widget(app.number_input, "考试年份").set_value(2022)
    run(app)
    click(app, "保存修改")
    (meta, _, chunks), = records(tmp_path)
    assert meta["year"] == chunks[0]["year"] == 2022
    assert (chunks[0]["page"], chunks[0]["question_no"]) == (2, "41")
    click(app, "重建索引")
    navigate(app, "真题溯源")
    assert not app.expander


def test_trace_requires_exam_and_service_error_is_recoverable(app, services):
    _, service = services
    service.answer.side_effect = [RuntimeError("private details"), Answer("再次提问成功")]
    upload(app, NOTE)
    navigate(app, "真题溯源")
    assert "先导入真题" in app.info[0].value
    navigate(app, "智能问答")
    app.chat_input[0].set_value("测试问题")
    run(app)
    assert "服务调用失败" in app.error[0].value and "private details" not in app.error[0].value
    assert not app.chat_message
    app.chat_input[0].set_value("测试问题")
    run(app)
    assert any(m.value == "再次提问成功" for m in app.markdown)


@pytest.mark.parametrize("text,kind", [
    ("3. 选出正确选项。\nA. 甲 B. 乙 C. 丙 D. 丁", "选择题"),
    ("第41题 【综合应用题】请设计一个算法。", "综合应用题"),
    ("41. 已知图 G。\n(1) 求路径。\n(2) 给出证明。", "综合题"),
    ("41. 已知 IP 地址是 10.0.0.1。", "题型未识别"),
    ("2. 选择正确项。\nA. 甲\nB. 乙\fC. 丙\nD. 丁", "选择题"),
])
def test_trace_displays_question_type_from_same_exam_question(app, services, text, kind):
    index, service = services
    select(app, "资料类型", "真题")
    widget(app.number_input, "真题年份").set_value(2024)
    upload(app, ("选题.txt", text.encode()))
    hit = index.index.call_args.args[0][-1]
    service.trace_exam.return_value = [RetrievedChunk(hit, 0.9)]
    navigate(app, "真题溯源")
    widget(app.text_input, "知识点或关键词").input("考点")
    click(app, "查找真题")
    assert kind in app.expander[0].label
    assert f"第 {hit.page} 页" in app.expander[0].label


@pytest.mark.parametrize("page, button, expected", [
    ("知识点总结", "生成总结", "知识点总结内容"),
    ("错题归因", "分析错因", "错因分析内容"),
])
def test_study_tools_show_citations(exam_app, page, button, expected):
    app = exam_app
    navigate(app, page)
    if page == "知识点总结":
        widget(app.text_input, "章节或知识点").input("栈")
    else:
        widget(app.text_area, "题干与作答过程").input("误把栈当成先进先出")
    click(app, button)
    assert any(m.value == expected for m in app.markdown)
    assert "第 41 题" in app.expander[0].label
