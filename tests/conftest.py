"""临时生成解析和界面测试共用的课件，无需下载样例或访问 data/。"""
import sys
from pathlib import Path

import pymupdf
import pytest

# 兼容从项目根目录直接执行 pytest 和 python -m pytest。
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def scan_image():
    """把中文正文渲染成纯图片，模拟纸质资料扫描件。"""
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for y in range(120, 700, 60):
            page.insert_text((60, y), "扫描图片中的栈和队列", fontname="china-s")
        return page.get_pixmap().tobytes("png")


@pytest.fixture
def mixed_pdf(tmp_path, scan_image):
    path = tmp_path / "混合课件.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((60, 100), "栈与队列", fontname="china-s")
        # 第 2、3 页只有重复页眉和页码可以提取。第 4 页为空白，不应提示 OCR。
        for n in (2, 3):
            page = pdf.new_page()
            page.insert_image(page.rect, stream=scan_image)
            page.insert_text((60, 40), "复习资料", fontname="china-s")
            page.insert_text((280, 800), str(n))
        pdf.new_page()
        rotated = pdf.new_page()
        rotated.insert_image(rotated.rect, stream=scan_image)
        rotated.set_rotation(90)
        pdf.new_page().insert_text((60, 100), "链表", fontname="china-s")
        pdf.save(path)
    return path
