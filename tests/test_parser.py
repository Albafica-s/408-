"""任务 1 的回归测试，只检查 parse 的返回值、页数和对外提示。"""
import warnings

import pymupdf
import pytest
from pptx import Presentation
from pptx.util import Inches

from src.models import DocType, Document, Subject
from src.parser import PDFTextWarning, parse


@pytest.fixture
def doc():
    return Document("demo", "课件.pdf", Subject.DS, DocType.COURSEWARE)


def test_pdf_orders_chinese_text_by_position_and_keeps_page_gaps(tmp_path, doc):
    path = tmp_path / "中文课件.PDF"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        # 故意先写正文，再写上方标题，检查提取顺序。
        page.insert_text((50, 160), "顺序表", fontname="china-s")
        page.insert_text((50, 60), "线性表", fontname="china-s")
        pdf.new_page()
        pdf.new_page().insert_text((50, 80), "链表", fontname="china-s")
        pdf.new_page()
        pdf.save(path)
    assert parse(str(path), doc) == [(1, "线性表\n顺序表"), (3, "链表")]
    assert doc.page_count == 4


def test_mixed_pdf_reports_only_suspect_pages(mixed_pdf, doc):
    with pytest.warns(PDFTextWarning, match="第 2–3、5 页.*OCR"):
        pages = parse(str(mixed_pdf), doc)
    assert pages == [(1, "栈与队列"), (6, "链表")]
    assert doc.page_count == 6


@pytest.mark.parametrize("footer", ["", "1", "17", "Page 3 / 9", "第 1 页 / 共 1 页"])
def test_scans_with_or_without_page_numbers(tmp_path, doc, scan_image, footer):
    path = tmp_path / "扫描件.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_image(page.rect, stream=scan_image)
        if footer:
            page.insert_text((200, 805), footer, fontname="china-s")
        pdf.save(path)
    with pytest.warns(PDFTextWarning, match="OCR"):
        assert parse(str(path), doc) == []
    assert doc.page_count == 1


def test_tiled_scan_preserves_short_text_in_body(tmp_path, doc, scan_image):
    path = tmp_path / "分块扫描.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for y in (0, 421):
            page.insert_image((20, y, 540, y + 410), stream=scan_image, keep_proportion=False)
        page.insert_text((160, 310), "1/2")
        pdf.save(path)
    with pytest.warns(PDFTextWarning, match="OCR"):
        assert parse(str(path), doc) == [(1, "1/2")]


def test_small_logo_and_existing_ocr_layer_do_not_trigger_warning(tmp_path, doc, scan_image):
    path = tmp_path / "文字课件.pdf"
    body = "队列遵循先进先出原则。"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_image((450, 20, 520, 100), stream=scan_image)
        page.insert_text((50, 70), "栈", fontname="china-s")
        page = pdf.new_page()
        page.insert_image(page.rect, stream=scan_image)
        for y in range(100, 600, 100):
            page.insert_text((80, y), body, fontname="china-s", render_mode=3)
        pdf.save(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", PDFTextWarning)
        assert parse(str(path), doc) == [(1, "栈"), (2, "\n".join([body] * 5))]


def test_blank_pdf_has_a_different_message_from_scan(tmp_path, doc):
    path = tmp_path / "空白.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(path)
    with pytest.warns(PDFTextWarning, match="空白") as notices:
        assert parse(str(path), doc) == []
    assert "OCR" not in str(notices[0].message)
    assert doc.page_count == 1


def test_encrypted_pdf_requests_decryption(tmp_path, doc):
    path = tmp_path / "加密.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="test-owner",
                 user_pw="test-reader")
    with pytest.raises(ValueError, match="解密"):
        parse(str(path), doc)


def test_pptx_text_group_table_and_blank_slide(tmp_path, doc):
    path = tmp_path / "课件.PPTX"
    slides = Presentation()
    blank = slides.slide_layouts[6]
    box = (Inches(1), Inches(1), Inches(4), Inches(1))
    slides.slides.add_slide(blank).shapes.add_textbox(*box).text = "栈与队列"
    slides.slides.add_slide(blank)
    shapes = slides.slides.add_slide(blank).shapes
    shapes.add_group_shape().shapes.add_textbox(*box).text = "操作"
    table = shapes.add_table(1, 2, *box).table
    table.cell(0, 0).text = "入栈"
    table.cell(0, 1).text = "出栈"
    slides.save(path)
    assert parse(str(path), doc) == [(1, "栈与队列"), (3, "操作\n入栈\t出栈")]
    assert doc.page_count == 3


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "gbk"])
def test_txt_chinese_encodings_and_paragraphs(tmp_path, doc, encoding):
    path = tmp_path / "复习笔记.TXT"
    path.write_bytes("第一段\r\n段内换行\r\n　\r\n\r\n第二段".encode(encoding))
    assert parse(str(path), doc) == [(1, "第一段\n段内换行"), (2, "第二段")]
    assert doc.page_count == 2


def test_txt_explicit_page_breaks_and_empty_file(tmp_path, doc):
    path = tmp_path / "笔记.txt"
    path.write_text("栈\n\n顺序栈\f \f队列", encoding="utf-8")
    assert parse(str(path), doc) == [(1, "栈\n\n顺序栈"), (3, "队列")]
    assert doc.page_count == 3
    path.write_text("\n\t ", encoding="utf-8")
    assert parse(str(path), doc) == []
    assert doc.page_count == 0


def test_rejects_unsupported_format(tmp_path, doc):
    with pytest.raises(ValueError, match="不支持"):
        parse(str(tmp_path / "课件.docx"), doc)


def test_pdf_image_only_diagram_is_reported_without_renumbering(tmp_path, doc, scan_image):
    path = tmp_path / "图片示意图.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_image((40, 100, 360, 420), stream=scan_image, keep_proportion=False)
        pdf.new_page().insert_text((40, 100), "后页", fontname="china-s")
        pdf.save(path)
    with pytest.warns(PDFTextWarning, match="第 1 页有图片"):
        assert parse(str(path), doc) == [(2, "后页")]


def test_pdf_same_position_overlay_and_distinct_repeated_lines(tmp_path, doc):
    path = tmp_path / "重复文本.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((60, 80), "内存", fontname="china-s")
        for y in (80, 80, 120):
            page.insert_text((60, y), "内存管理", fontname="china-s")
        pdf.save(path)
    assert parse(str(path), doc) == [(1, "内存管理\n内存管理")]


def test_pdf_font_mapping_and_heading_order(monkeypatch, tmp_path, doc):
    path = tmp_path / "标题.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(path)

    def line(text, x, y, font="normal", height=10):
        chars = [{"c": c, "origin": (x + 10*i, y)} for i, c in enumerate(text)]
        return {"bbox": (x, y-height, x+10*len(text), y+2),
                "spans": [{"font": font, "chars": chars}]}

    lines = [line("议", 104, 20), line("3.1 协", 50, 20, height=15),
             line("网络体系结构", 70, 40), line("2.", 50, 41),
             line("另一行", 70, 60), line("3.", 50, 80),
             line("\x84\x89\x99\uf06eØ", 50, 100, "Wingdings-Regular"),
             line("Ø", 50, 120), line("\uf0b4", 50, 140, "Symbol")]
    monkeypatch.setattr(pymupdf.Page, "get_text", lambda *a, **k: {"blocks": [{"lines": lines}]})
    assert parse(str(path), doc) == [
        (1, "3.1 协议\n2. 网络体系结构\n另一行\n3.\n▪▪❖■➢\nØ\n×")
    ]


def test_txt_keeps_page_numbers_after_blank_and_trailing_pages(tmp_path, doc):
    path = tmp_path / "分页笔记.txt"
    path.write_text("\f栈\f\f队列\f", encoding="utf-8-sig")
    assert parse(str(path), doc) == [(2, "栈"), (4, "队列")]
    assert doc.page_count == 5
