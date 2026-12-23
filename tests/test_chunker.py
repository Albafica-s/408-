"""任务 2：验证切分后能按原页还原文本，并能准确引用。"""
import pytest

from src.chunker import split
from src.models import DocType, Document, Subject


@pytest.fixture
def doc():
    return Document("ds", "数据结构.pdf", Subject.DS, DocType.COURSEWARE)


@pytest.mark.parametrize("length", [300, 500, 700, 701, 749, 750, 950, 1151, 1400, 2400])
def test_length_overlap_and_no_lost_text(doc, length):
    text = "".join(chr(0x4E00 + i) for i in range(length))
    chunks = split(doc, [(3, text)])
    assert all(300 <= len(c.text) <= 700 for c in chunks)
    if length in (500, 950, 1400):
        # 每多一片恰好多 450 个新字时，各片都应达到目标长度。
        assert all(len(c.text) == 500 for c in chunks)
    for left, right in zip(chunks, chunks[1:]):
        assert left.text[-50:] == right.text[:50]
    assert chunks[0].text + "".join(c.text[50:] for c in chunks[1:]) == text


@pytest.mark.parametrize("length, count", [(701, 2), (750, 2), (1151, 2), (1300, 3), (2400, 5)])
def test_balance_unbroken_text_instead_of_leaving_a_short_tail(doc, length, count):
    chunks = split(doc, [(1, "甲" * length)])
    sizes = [len(c.text) for c in chunks]
    assert len(sizes) == count
    assert max(sizes) - min(sizes) <= 1
    assert sum(sizes) == length + 50 * (count - 1)


def test_distant_sentence_end_does_not_force_an_extra_piece(doc):
    text = "甲" * 309 + "。" + "乙" * 740
    chunks = split(doc, [(2, text)])
    assert len(chunks) == 2
    assert chunks[0].text + chunks[1].text[50:] == text
    assert all(300 <= len(c.text) <= 700 for c in chunks)


@pytest.mark.parametrize("boundary", ["。", "\n\n"])
def test_prefer_natural_break(doc, boundary):
    first = "树" * 475 + boundary
    # PDF 的视觉换行比句末更靠近第 500 字，也应优先保留完整句子。
    rest = "图" * 23 + "\n" + "边" * 460
    chunks = split(doc, [(1, first + rest)])
    assert chunks[0].text == first
    assert chunks[1].text == first[-50:] + rest


def test_ids_unique_across_pages_and_documents(doc):
    pages = [(1, "栈" * 900), (4, "队列" * 450)]
    other = Document("os", "进程.pdf", Subject.OS, DocType.NOTES)
    chunks = split(doc, pages) + split(other, pages)
    ids = [c.chunk_id for c in chunks]
    assert len(set(ids)) == len(ids) == 8
    assert ids == [f"{prefix}:{i}" for prefix in ("ds", "os") for i in range(4)]
    assert [c.page for c in chunks[:4]] == [1, 1, 4, 4]
    for c in chunks:
        assert c.text in dict(pages)[c.page]
        source = doc if c.doc_id == "ds" else other
        assert (c.subject, c.doc_type) == (source.subject, source.doc_type)
        assert c.year is None and c.question_no == ""


def test_short_pages_keep_original_numbers(doc):
    assert split(doc, []) == []
    chunks = split(doc, [(1, "封面"), (2, " \n"), (5, "结束")])
    assert [(c.page, c.text) for c in chunks] == [(1, "封面"), (5, "结束")]


def test_exam_continuation_after_filtered_page_keeps_parent_and_original_page():
    exam = Document("exam", "模拟卷.pdf", Subject.OS, DocType.EXAM, 2024)
    pages = [(1, "第41题 请求分页\n1. 计算缺页率。"), (2, "2"),
             (3, "2. 列出换出的页。\n第42题 进程调度")]
    pieces = split(exam, pages)
    assert [(c.chunk_id, c.page, c.question_no) for c in pieces] == [
        ("exam:0", 1, "41"), ("exam:1", 3, "41"), ("exam:2", 3, "42"),
    ]
    assert pieces[1].text + pieces[2].text == pages[2][1]
    assert all(c.year == 2024 for c in pieces)


def test_skip_only_page_numbers_and_thanks_without_renumbering(doc):
    pages = [
        (1, "栈与队列"), (2, " 02 "), (3, "第 3 页 / 共 10 页"), (4, "— 4 —"),
        (5, "5 / 10"), (6, "Page 6 of 10"), (7, "Thank you!"),
        (8, "谢谢大家！\n8"), (9, "感谢聆听。"), (10, "队列是先进先出结构。"),
    ]
    chunks = split(doc, pages)
    assert [(c.chunk_id, c.page, c.text) for c in chunks] == [
        ("ds:0", 1, "栈与队列"), ("ds:1", 10, "队列是先进先出结构。")
    ]


def test_short_content_is_not_removed_or_padded(doc):
    pages = [(1, "2024"), (2, "0"), (3, "第 3 页\n指令长度为 32 位。"),
             (4, "谢谢大家！\n思考题：为什么需要虚拟内存？"), (5, "链" * 299),
             (12, "1 2")]
    assert [(c.page, c.text) for c in split(doc, pages)] == pages


def test_only_whole_short_pages_survive_in_courseware_and_notes(doc):
    pages = [(1, "甲" * 299), (2, "目录\n第一章 线性表……1\n第二章 栈……9"),
             (3, "树" * 701), (4, "图" * 1151), (5, "第 5 页"), (6, "致谢")]
    for kind in (DocType.COURSEWARE, DocType.NOTES):
        doc.doc_type = kind
        chunks = split(doc, pages)
        assert [(c.page, c.text) for c in chunks if len(c.text) < 300] == [pages[0]]
        assert [c.page for c in chunks] == [1, 3, 3, 4, 4]
        assert all(len(c.text) <= 700 for c in chunks)


def test_only_pure_contents_pages_are_removed_without_renumbering(doc):
    pages = [(1, "目 录"), (2, "目录\n1. 线性表\n2. 队列\n第 2 页"),
             (3, "Contents\nStacks .... 1\nQueues .... 6"),
             (4, "目录\n第一章 文件系统\n目录项记录文件名和索引节点号。"),
             (5, "目录结构\n1. 单级目录\n2. 树形目录"),
             (6, "目录\n1. 栈的特点是什么？\n2. 举例说明。"),
             (7, "目录\n/var/log 存放日志")]
    assert [(c.page, c.text) for c in split(doc, pages)] == pages[3:]


def test_ignore_noise_before_splitting_questions_and_keep_short_answers():
    doc = Document("exam", "真题.pdf", Subject.DS, DocType.EXAM, year=2024)
    pages = [(1, "41. 计算树高。"), (2, "第 2 页"), (3, "高度为 4。\n42. 说明原因。"),
             (4, "Thanks!")]
    chunks = split(doc, pages)
    assert [(c.page, c.question_no, c.text) for c in chunks] == [
        (1, "41", "41. 计算树高。"), (3, "41", "高度为 4。\n"), (3, "42", "42. 说明原因。")
    ]


def test_chapter_changes_at_heading_and_continues_on_next_page(doc):
    first = "第一章 绪论\n" + "甲" * 480 + "\n"
    second = "第2章 线性表\n" + "乙" * 440
    chunks = split(doc, [(1, first + second), (2, "顺序表")])
    assert chunks[0].text == first
    assert [c.chapter for c in chunks] == ["第一章 绪论", "第2章 线性表", "第2章 线性表"]


def test_next_page_uses_last_heading_of_short_page(doc):
    pages = [(2, "第一章 绪论\n概念\n第二章 栈\n基本操作"), (3, "出栈与入栈")]
    assert split(doc, pages)[-1].chapter == "第二章 栈"


def test_exam_question_numbers_and_continuation():
    doc = Document("exam", "真题.pdf", Subject.CN, DocType.EXAM, year=2024)
    pages = [(2, "第 35 题 解释三次握手。\n36. " + "协议" * 450),
             (3, "续上题的选项\n37、路由器工作在哪一层？")]
    chunks = split(doc, pages)
    assert [(c.page, c.question_no) for c in chunks] == [
        (2, "35"), (2, "36"), (2, "36"), (3, "36"), (3, "37")
    ]
    assert all(c.year == 2024 and c.doc_type == DocType.EXAM for c in chunks)
    assert "36." not in chunks[0].text and "37、" not in chunks[3].text


def test_exam_missing_metadata_is_not_guessed():
    doc = Document("exam", "真题.pdf", Subject.OS, DocType.EXAM)
    with pytest.raises(ValueError, match="年份"):
        split(doc, [(1, "1. 进程调度")])
    doc.year = 2024
    assert split(doc, [(1, "没有题号的文本")])[0].question_no == "未识别"


@pytest.mark.parametrize("marker", ["41.", "41)", "【41】"])
def test_subquestions_keep_parent_number_across_pages(marker):
    doc = Document("ds24", "真题.pdf", Subject.DS, DocType.EXAM, year=2024)
    first = f"{marker} 请回答下列问题：\n1) 建立二叉树。\n2）给出树的高度。"
    continued = "3) 写出中序遍历序列。\n（4）给出时间复杂度。\n"
    next_question = "42. 说明快速排序的思想。"
    chunks = split(doc, [(8, first), (9, continued + next_question)])
    assert [(c.page, c.question_no, c.text) for c in chunks] == [
        (8, "41", first), (9, "41", continued), (9, "42", next_question)
    ]


@pytest.mark.parametrize("separator", [".", "．", "、"])
def test_short_exam_sections_keep_question_41_until_explicit_next_question(separator):
    doc = Document("ds24", "模拟题.pdf", Subject.DS, DocType.EXAM, year=2024)
    first = f"第41题 栈的操作。\n1{separator} 写出栈顶元素。\n2{separator} 写出栈底元素。"
    continued = f"3{separator} 写出出栈顺序。\n"
    next_question = "42. 说明队列的特点。\n"
    restart = "第1题 新试卷。"
    chunks = split(doc, [(1, first), (3, continued + next_question + restart)])
    assert [(c.page, c.question_no, c.text) for c in chunks] == [
        (1, "41", first), (3, "41", continued), (3, "42", next_question), (3, "1", restart)
    ]


def test_parenthesis_can_also_number_main_questions():
    doc = Document("ds24", "真题.pdf", Subject.DS, DocType.EXAM, year=2024)
    pages = [(1, "1) 栈的性质是什么？"), (2, "2）队列的性质是什么？")]
    assert [c.question_no for c in split(doc, pages)] == ["1", "2"]


def test_low_numbered_question_does_not_split_at_second_subquestion():
    doc = Document("ds24", "真题.pdf", Subject.DS, DocType.EXAM, year=2024)
    first = "第1题 请回答：\n1) 入栈。\n2) 出栈。\n"
    chunks = split(doc, [(1, first + "第2题 解释队列。")])
    assert [c.question_no for c in chunks] == ["1", "2"]
    assert chunks[0].text == first


def test_bracketed_exam_numbers_keep_original_text():
    doc = Document("cn24", "真题.pdf", Subject.CN, DocType.EXAM, year=2024)
    first = "【35】路由器工作在哪一层？\n"
    second = "　【 36 】如何进行流量控制？\n"
    third = "[37] 给出一个例子。"
    chunks = split(doc, [(6, first + second + third)])
    assert [(c.question_no, c.text) for c in chunks] == [
        ("35", first), ("36", second), ("37", third)
    ]


@pytest.mark.parametrize("dot", [".", "．"])
def test_year_after_number_but_not_decimal_or_ip(dot):
    doc = Document("cn24", "真题.pdf", Subject.CN, DocType.EXAM, year=2024)
    first = f"1{dot} 网络延迟为\n3{dot}5 ms，目的地址为\n192{dot}168{dot}1{dot}1。\n"
    second = f"2{dot}2024年某系统使用了哪种队列？"
    chunks = split(doc, [(1, first + second)])
    assert [(c.question_no, c.text) for c in chunks] == [("1", first), ("2", second)]
