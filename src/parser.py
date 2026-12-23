"""负责人 A：PDF/PPTX/TXT 解析，保留页码。"""
import re
import warnings
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import pymupdf
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

from .models import Document


class PDFTextWarning(UserWarning):
    """供导入界面显示的 PDF 文字提取提示。"""


# 图片占页面至少一半且文字很少时才检查扫描风险，避免把校徽、插图当作扫描件。
_IMAGE_RATIO = 0.5
_SPARSE_CHARS = 40
_MARGIN_RATIO = 0.1
_PAGE_LABEL = re.compile(
    r"第\d+页(?:[/，,]?共\d+页)?|page\d+(?:(?:of|/)\d+)?|[-—–]\d+[-—–]",
    re.I,
)


# 仅在对应符号字体内转换，避免把普通正文里的 Ø 等字符误作项目符号。
_WINGDINGS = str.maketrans({
    "Ø": "➢", "\x99": "❖", "\x84": "▪", "\x89": "▪",
    "\uf06e": "■", "\uf06c": "●", "\uf070": "❑", "\uf075": "◆", "\uf0d8": "➢",
})
_PREFIX = re.compile(r"\d+[.．]|\(\d+\)|•")


def _join_heading(rows, text, box):
    """标题尾部的单字有时先于编号导出，只拼接同一行向右连续的汉字。"""
    i = len(rows)
    while i and re.fullmatch(r"[一-鿿]", rows[i-1][0]):
        i -= 1
    if i == len(rows):
        return text, box
    bounds = pymupdf.Rect(box)
    for value, part in rows[i:]:
        width = part[2] - part[0]
        if not (0 <= part[0] - bounds.x1 <= width and box[1] <= part[1] < part[3] <= box[3]):
            return text, box
        bounds |= part
    text += "".join(value for value, _ in rows[i:])
    del rows[i:]
    return text, tuple(bounds)


def _pdf_lines(page) -> list[tuple[str, tuple]]:
    """保留版面顺序，合并课件导出时在同一位置重复绘制的文字。"""
    data = page.get_text("rawdict", flags=pymupdf.TEXTFLAGS_TEXT, sort=True)
    rows = []
    for block in data["blocks"]:
        for line in block["lines"]:
            glyphs = []
            for span in line["spans"]:
                font = span["font"]
                for char in span["chars"]:
                    value = char["c"]
                    if font.startswith("Wingdings"):
                        value = value.translate(_WINGDINGS)
                    elif font == "Symbol" and value == "\uf0b4":
                        value = "×"
                    x, y = char["origin"]
                    glyphs.append((value, round(x, 1), round(y, 1)))
            if glyphs:
                rows.append((glyphs, line["bbox"]))

    # 完整行优先于零碎的重影。只去掉字形和坐标都相同的副本，异处重复保留。
    seen = set()
    texts = [""] * len(rows)
    for i in sorted(range(len(rows)), key=lambda j: -len(rows[j][0])):
        glyphs = rows[i][0]
        texts[i] = "".join(g[0] for g in glyphs if g not in seen)
        seen.update(glyphs)

    result = []
    last_origin = None
    for text, (glyphs, box) in zip(texts, rows):
        if not text.strip():
            continue
        _, x, y = glyphs[0]
        # 单独绘制的序号常因字体高度不同排到标题之后。只调整紧邻的同一行。
        if last_origin and _PREFIX.fullmatch(text.strip()):
            prev_x, prev_y = last_origin
            if x < prev_x and abs(box[2] - prev_x) <= 6 and abs(y - prev_y) <= 2:
                title, old_box = result[-1]
                result[-1] = (text.strip() + " " + title, tuple(pymupdf.Rect(box) | old_box))
                continue
        if re.match(r"^\d+(?:\.\d+)+\s+.*[一-鿿]$", text):
            text, box = _join_heading(result, text, box)
        result.append((text, box))
        last_origin = (x, y)
    return result


def _image_ratio(page, bounds) -> float:
    # 只读取图片位置，不渲染页面。合计分块扫描图的面积，同一位置不重复计算。
    boxes = {tuple(image["bbox"]) for image in page.get_image_info()}
    area = sum((pymupdf.Rect(box) & bounds).get_area() for box in boxes)
    return area / bounds.get_area() if bounds.get_area() else 0


def _scan_content(lines, height: float, number: int):
    """剔除扫描图上叠加的页码，其余文字标注是否位于页眉或页脚区域。"""
    for value, box in lines:
        label = "".join(value.split())
        if not label or _PAGE_LABEL.fullmatch(label):
            continue
        y = (box[1] + box[3]) / 2
        near_edge = min(y, height - y) <= height * _MARGIN_RATIO
        # 印刷页码可能与文件页序不同。正文区的分数（如 1/2）不能当作页码。
        if near_edge and re.fullmatch(r"\d{1,3}(?:/\d+)?", label):
            continue
        if value.strip().lstrip("0") == str(number):
            continue
        yield label, near_edge


def _page_ranges(numbers: list[int]) -> str:
    """将有序页码压缩成“2–4、7”，便于显示长扫描件的提示。"""
    ranges = []
    start = last = numbers[0]
    for n in numbers[1:]:
        if n != last + 1:
            ranges.append(str(start) if start == last else f"{start}–{last}")
            start = n
        last = n
    ranges.append(str(start) if start == last else f"{start}–{last}")
    return "、".join(ranges)


def _pdf_pages(path: Path, doc: Document) -> list[tuple[int, str]]:
    pages = {}
    suspected = []
    diagrams = []
    margins = defaultdict(list)
    with pymupdf.open(path) as pdf:
        if pdf.needs_pass:
            raise ValueError("PDF 已加密，请先解密后再导入。")
        doc.page_count = pdf.page_count
        for number, page in enumerate(pdf, 1):
            # 按版面位置读取文本块，避免后添加的标题排到正文之后。
            lines = _pdf_lines(page)
            text = "\n".join(value for value, _ in lines).strip()
            if text:
                pages[number] = text

            # 文字和图片坐标都基于未旋转页面。已有充分文字层的 PDF 可直接使用。
            bounds = page.rect * page.derotation_matrix
            if len("".join(text.split())) > _SPARSE_CHARS:
                continue
            ratio = _image_ratio(page, bounds)
            if ratio < _IMAGE_RATIO:
                # 图解页有时由数十张小图拼成，面积小于半页，单独提示而不判为扫描件。
                if not text and ratio >= 0.08:
                    diagrams.append(number)
                continue
            suspected.append(number)
            content = list(_scan_content(lines, bounds.height, number))
            if not content:
                pages.pop(number, None)
            elif all(near_edge for _, near_edge in content):
                # 只把在不同页重复出现的边缘文字认作页眉或页脚，单独的短标题保留。
                margins[tuple(label for label, _ in content)].append(number)

    for repeated in margins.values():
        if len(repeated) >= 2:
            for number in repeated:
                del pages[number]

    if suspected:
        status = "已保留可提取的文字。" if pages else "未提取到有效正文。"
        warnings.warn(
            f"第 {_page_ranges(suspected)} 页疑似含扫描内容。{status}"
            "请核对原页，如有缺失，请先进行 OCR 文字识别再导入。",
            PDFTextWarning, stacklevel=3,
        )
    if diagrams:
        warnings.warn(
            f"第 {_page_ranges(diagrams)} 页有图片但无可提取文字，已跳过。"
            "请核对原图，如需检索图中文字可补充文字笔记或进行 OCR。",
            PDFTextWarning, stacklevel=3,
        )
    if not pages and not suspected and not diagrams:
        warnings.warn("PDF 未提取到文字，请检查文件是否为空白或缺少文字层。",
                      PDFTextWarning, stacklevel=3)
    return list(pages.items())


def _shape_texts(shapes) -> Iterator[str]:
    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _shape_texts(shape.shapes)
        elif shape.has_text_frame:
            yield shape.text
        elif shape.has_table:
            for row in shape.table.rows:
                yield "\t".join(cell.text for cell in row.cells)


def _txt_pages(path: Path) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        # 兼容 Windows 上用 GBK 保存的中文笔记。
        text = path.read_text(encoding="gb18030")

    # 优先保留显式分页符。普通笔记按空行划分段落，段内换行保留。
    if "\f" in text:
        return text.split("\f")
    text = text.strip()
    return re.split(r"\n(?:[ \t　]*\n)+", text) if text else []


def parse(file_path: str, doc: Document) -> list[tuple[int, str]]:
    """返回非空页及原页码，doc.page_count 记录包含空页的总页数。"""
    path = Path(file_path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _pdf_pages(path, doc)
    elif suffix == ".pptx":
        slides = Presentation(path).slides
        texts = ("\n".join(_shape_texts(slide.shapes)) for slide in slides)
    elif suffix == ".txt":
        texts = _txt_pages(path)
    else:
        raise ValueError("不支持该文件格式，请上传 PDF、PPTX 或 TXT 文件。")

    pages = []
    page_count = 0
    # 先编号再跳过空页，后续引用才能定位到原文。
    for page_count, text in enumerate(texts, start=1):
        text = text.strip()
        if text:
            pages.append((page_count, text))
    doc.page_count = page_count

    return pages
