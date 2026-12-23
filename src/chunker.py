"""按原页切分资料。同一页的不同真题单独切分，避免引用串题。"""
import re
from collections.abc import Iterator
from math import ceil

from .config import CHUNK_OVERLAP, CHUNK_SIZE
from .models import Chunk, DocType, Document


_MIN_SIZE = 300
_MAX_SIZE = 700
_CHAPTER = re.compile(r"^[ \t]*第[一二三四五六七八九十百零〇\d]+章[^\n]{0,60}$", re.M)
_BREAK = re.compile(r"[。！？!?]|\n{2,}")
_LINE_BREAK = re.compile(r"\n")
_PAGE_LABEL = re.compile(
    r"第\d+页(?:[/，,]?共\d+页)?|page\d+(?:of\d+)?|[-—–]\d+[-—–]"
)
_PAGE_COUNTER = re.compile(r"(\d+)(?:\s*/\s*\d+)?")
_THANKS = re.compile(
    r"致谢|(?:谢谢|感谢)(?:大家)?(?:的?(?:观看|聆听|收看|倾听))?"
    r"|thanks|thankyou(?:for(?:listening|watching))?"
)
_CONTENTS_TITLE = re.compile(r"(?:目录|(?:tableof)?contents)[:：]?")
_CONTENTS_ENTRY = re.compile(
    r".{1,100}?(?:[.．·…]{2,}|…)\s*\d+"  # 标题和页码之间有引导点
    r"|(?:第[一二三四五六七八九十百零〇\d]+[章节篇]|[一二三四五六七八九十]+[、.]"
    r"|\d+(?:\.\d+)*(?:[、.．]|\s+))\s*\S.*"
)
# 只匹配行首。点号后紧跟数字通常是小数或 IP，允许“2.2024年…”这种题干。
_QUESTION = re.compile(
    r"^[ \t　]*(?:"
    r"第[ \t　]*(\d{1,3})[ \t　]*题"
    r"|【[ \t　]*(\d{1,3})[ \t　]*】"
    r"|\[[ \t　]*(\d{1,3})[ \t　]*\]"
    r"|(?P<bare>\d{1,3})[ \t　]*(?:[、)）]|[.．](?!\d)|[.．](?=\d{4}年))"
    r")",
    re.M,
)


def _is_noise_page(page: int, text: str) -> bool:
    """仅判断整页是否可跳过。混有正文时，原页文本保持不变。"""
    contents = False
    for line in text.splitlines():
        label = "".join(line.split()).casefold()
        if not label or _PAGE_LABEL.fullmatch(label):
            continue
        # 裸数字和“当前页/总页数”容易与年份、公式混淆，核对原页码后才跳过。
        counter = _PAGE_COUNTER.fullmatch(line.strip())
        if counter and counter[1].lstrip("0") == str(page):
            continue
        if _THANKS.fullmatch(label.rstrip("。.!！")):
            continue
        # 目录必须有独立标题，后续每行都应是目录项。避免误删“目录结构”等正文。
        if not contents:
            if not _CONTENTS_TITLE.fullmatch(label):
                return False
            contents = True
        elif re.search(r"[。！？!?；;]", line) or not _CONTENTS_ENTRY.fullmatch(line.strip()):
            return False
    return True


def _cut_position(text: str, start: int, remaining: int) -> int:
    """按剩余片数均分，再在不产生过短或过长尾片的范围内找自然断点。"""
    # 后续每片复用 50 字，只消耗 250～650 个新字。
    after = remaining - 1
    earliest = max(start + _MIN_SIZE, len(text) - after * (_MAX_SIZE - CHUNK_OVERLAP))
    latest = min(start + _MAX_SIZE, len(text) - after * (_MIN_SIZE - CHUNK_OVERLAP))
    # 每次按实际切点重算平均长度，前面的偏差由后面各片共同分担。
    target = start + round((len(text) - start + after * CHUNK_OVERLAP) / remaining)
    heading = _CHAPTER.search(text, earliest, latest)
    if heading:
        return heading.start()

    # PDF 中单个换行可能只因排版产生。找不到段落或句末时才考虑它。
    for pattern in (_BREAK, _LINE_BREAK):
        ends = [m.end() for m in pattern.finditer(text, earliest - 1, latest)]
        if ends:
            return min(ends, key=lambda pos: abs(pos - target))
    return target


def _pieces(text: str) -> Iterator[str]:
    # 有效短页或独立短题不补字、不跨页拼接，确保引用指向正确的原文。
    if len(text) <= _MAX_SIZE:
        yield text
        return

    # n 片总共覆盖 n * 500 - (n - 1) * 50 个原文字。先估算片数，
    # 还要保证每片最多 700 字，例如 701 字至少需要两片。
    length = len(text) - CHUNK_OVERLAP
    count = max(
        round(length / (CHUNK_SIZE - CHUNK_OVERLAP)),
        ceil(length / (_MAX_SIZE - CHUNK_OVERLAP)),
    )
    start = 0
    for remaining in range(count, 1, -1):
        end = _cut_position(text, start, remaining)
        yield text[start:end]
        start = end - CHUNK_OVERLAP
    yield text[start:]


def _exam_sections(pages: list[tuple[int, str]]) -> Iterator[tuple[int, str, str]]:
    """跨页保留大题编号和编号样式，返回原页码、题号和该页的题目原文。"""
    number = "未识别"
    paren_style = False
    for page, text in pages:
        start = 0
        for match in _QUESTION.finditer(text):
            # 每种题号格式只有一个捕获组有值，保留原文中的数字。
            candidate = next(n for n in match.groups() if n is not None)
            is_paren = match[0].endswith((")", "）"))
            # 两位数以上大题下的“1. / 2、”按小问处理。“第1题”“【1】”仍可重置题号。
            if match["bare"] and number != "未识别" and int(candidate) < 10 <= int(number):
                continue
            # “41. … 1) … 2)”中的小问属于 41 题。若大题本身以右括号
            # 编号，只有递增的右括号编号才算新题，避免小问从 1 重新起算。
            if is_paren and number != "未识别":
                if not paren_style or int(candidate) <= int(number):
                    continue
            if match.start() > start:
                yield page, number, text[start:match.start()]
            number, paren_style = candidate, is_paren
            start = match.start()
        yield page, number, text[start:]


def split(doc: Document, pages: list[tuple[int, str]]) -> list[Chunk]:
    """每份文档连续编号，页码直接采用解析器给出的原始页码。"""
    is_exam = doc.doc_type == DocType.EXAM
    if is_exam and doc.year is None:
        raise ValueError("请先为真题标注年份。")

    chunks = []
    chapter = ""
    # 在分题前判断整页，避免把题内的短答案当成页码。
    content = [(page, text) for page, text in pages if not _is_noise_page(page, text)]
    sections = _exam_sections(content) if is_exam else ((page, "", text) for page, text in content)
    for page, question_no, section in sections:
        if not section.strip():
            continue
        for piece in _pieces(section):
            headings = _CHAPTER.findall(piece)
            if headings:
                chapter = headings[0].strip()
            chunks.append(Chunk(
                chunk_id=f"{doc.doc_id}:{len(chunks)}",
                doc_id=doc.doc_id,
                text=piece,
                subject=doc.subject,
                doc_type=doc.doc_type,
                page=page,
                chapter=chapter,
                year=doc.year,
                question_no=question_no,
            ))
            # 短页可能同时列出多个章节，后续正文延续最后一个标题。
            if headings:
                chapter = headings[-1].strip()
    return chunks
