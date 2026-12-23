"""四科检索、引用和拒答评估。--audit 只查题集，--replay 离线复算已保存的回答。"""
import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import chunker, config, parser, qa, retriever
from src.figure_captions import FigureChunk, with_captions
from src.models import Document, DocType, Subject

MODES = ("纯向量", "纯 BM25", "混合检索")
K = 5
OUT = ROOT / "data" / "eval"
DEFAULT_SAMPLES = ROOT / "data"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def location(chunk, files):
    return dict(filename=files[chunk.doc_id], subject=chunk.subject.value, page=chunk.page,
                year=chunk.year, question_no=chunk.question_no,
                **({"source": chunk.source} if isinstance(chunk, FigureChunk) else {}))


def matches(q, chunk, files):
    """只看当前候选本身。相邻页可命中，但不能借用同页其他片段里的锚点。"""
    return (q["expected_grounded"] and files[chunk.doc_id] == q["filename"]
            and abs(chunk.page - q["page"]) <= 1 and q["anchor"] in chunk.text)


def validate_questions(questions):
    if not 30 <= len(questions) <= 35:
        raise ValueError("题集总数须为 30 至 35（含拒答题）。")
    for field in ("id", "question"):
        values = [q[field].strip() for q in questions]
        if not all(values) or len(set(values)) != len(values):
            raise ValueError(f"{field} 为空或重复。")
    if any(type(q.get("expected_grounded")) is not bool for q in questions):
        raise ValueError("expected_grounded 必须为布尔值。")
    positive = [q for q in questions if q["expected_grounded"]]
    counts = Counter(q["subject"] for q in positive)
    if (set(counts) != {s.value for s in Subject}
            or max(counts.values()) - min(counts.values()) > 1):
        raise ValueError("可答题须覆盖四科且分布均衡。")
    if not 3 <= len(questions) - len(positive) <= 5:
        raise ValueError("需要 3 至 5 道库外拒答题。")
    for q in questions:
        Subject(q["subject"])
        if q["expected_grounded"]:
            if (type(q["page"]) is not int or q["page"] < 1
                    or len("".join(q["anchor"].split())) < 4):
                raise ValueError(f"{q['id']} 页码无效或锚点不足 4 个字符。")
        elif not q.get("absence_terms") or not all(t.strip() for t in q["absence_terms"]):
            raise ValueError(f"{q['id']} 缺少库外主题核查词。")
    print(f"共 {len(questions)} 题，可答 {len(positive)} 题，拒答 {len(questions)-len(positive)} 题。",
          "可答分科", dict(counts))


def audit(questions, pages, files, chunks):
    # 计次使用解析器原页，避免重叠 50 字造成重复计数。匹配时不删除空白。
    checks = []
    invalid = []
    print("题号 | 标注页 | 锚点 | 标注页出现 | 同文件其他页次数")
    for q in questions:
        if not q["expected_grounded"]:
            continue
        name, page, anchor = q["filename"], q["page"], q["anchor"]
        original = pages[name]
        present = anchor in original.get(page, "")
        other = sum(text.count(anchor) for n, text in original.items() if n != page)
        exact = any(
            files[c.doc_id] == name and c.page == page and c.subject.value == q["subject"]
            and c.year == q.get("year") and c.question_no == q.get("question_no", "")
            and anchor in c.text for c in chunks.values()
        )
        print(q["id"], page, anchor, "是" if present else "否", other, sep=" | ")
        checks.append(dict(id=q["id"], page=page, anchor=anchor, present=present,
                           other_occurrences=other, in_labeled_chunk=exact))
        if not present or not exact:
            invalid.append(q["id"])
    # 关键词扫描只用于筛查库外题，绝不把这些词或预期状态传给模型。
    texts = ["".join(t.split()).casefold() for doc in pages.values() for t in doc.values()]
    for q in questions:
        if q["expected_grounded"]:
            continue
        terms = {term: sum(t.count("".join(term.split()).casefold()) for t in texts)
                 for term in q["absence_terms"]}
        print(q["id"], "全库核查", "、".join(f"{t}={n}" for t, n in terms.items()))
        checks.append(dict(id=q["id"], terms=terms))
        if any(terms.values()):
            invalid.append(q["id"])
    if invalid:
        raise ValueError(f"请复核标注页、可检索片段、题号或库外题范围：{invalid}")
    return checks


def load_data(folder):
    questions = read(ROOT / "tests/eval_set.json")
    validate_questions(questions)
    files, chunks, pages = {}, {}, {}
    for i, m in enumerate(read(folder / "samples.json")):
        doc = Document(f"s{i:02}", m["file"], Subject(m["subject"]), DocType(m["kind"]), m["year"])
        if doc.filename in pages:
            raise ValueError(f"样例文件名重复：{doc.filename}")
        files[doc.doc_id] = doc.filename
        parsed = parser.parse(str(folder / doc.filename), doc)
        pages[doc.filename] = dict(parsed)
        digest = hashlib.sha256((folder / doc.filename).read_bytes()).hexdigest()
        parts = with_captions(doc, digest, chunker.split(doc, parsed))
        for part in parts:
            if isinstance(part, FigureChunk):
                pages[doc.filename][part.page] = part.text
        if not parts:
            raise ValueError(f"资料未切出正文 {doc.filename}")
        chunks.update({c.chunk_id: c for c in parts})
    print(f"{len(files)} 份资料，{len(chunks)} 片。真题 TXT 为人为编排的逻辑页。")
    figures = sum(isinstance(c, FigureChunk) for c in chunks.values())
    print(f"解析正文 {len(chunks)-figures} 片，人工补录 {figures} 片。")
    if (len(files), len(chunks), figures) != (14, 294, 9):
        raise ValueError("本轮评估要求 14 份样例、285 片正文和 9 片图注，请核对样例版本。")
    checks = audit(questions, pages, files, chunks)
    # 回放时核对实际检索语料，防止同名文件或切分规则变化后沿用旧分数。
    data = json.dumps([asdict(c) for c in chunks.values()], ensure_ascii=False, sort_keys=True)
    return questions, files, chunks, checks, hashlib.sha256(data.encode()).hexdigest()


def rankings(engine, question):
    # 两路各最多 20 条。取完整并集，避免先截断混合 Top-5 导致单路基线丢候选。
    union = engine.search(question, top_k=2 * config.RECALL_K)

    def single(field):
        positive = (h for h in union if getattr(h, field) > 0)
        return sorted(positive, key=lambda h: (-getattr(h, field), h.chunk.chunk_id))[:K]

    return (single("vector_score"), single("bm25_score"), union[:K])


class FixedResults:
    """把本组实际 Top-5 交给原有问答模块，防止生成时再次走混合检索。"""
    def __init__(self, hits):
        self.hits = hits

    def search(self, query, top_k=K, subject=None, doc_type=None):
        return self.hits[:top_k]


def generate(question, hits):
    service = qa.QAServiceImpl(FixedResults(hits))
    for attempt in range(3):
        try:
            return asdict(service.answer(question))
        except (URLError, TimeoutError, json.JSONDecodeError) as exc:
            if isinstance(exc, HTTPError) and exc.code not in (429, 500, 502, 503, 504):
                raise
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))


def experiment(questions, files, chunks, index):
    if config.TOP_K != K or config.RECALL_K < K:
        raise ValueError("请核对 TOP_K 与 RECALL_K。")
    if not config.LLM_API_KEY.strip() or not config.EMBED_API_KEY.strip():
        raise RuntimeError("请配置项目的 LLM_API_KEY 与 EMBED_API_KEY。")
    retriever._INDEX_DIR = index
    engine = retriever.HybridRetriever()
    name = engine._current()
    if name:
        engine._restore(name)
        if {c.chunk_id: c for c in engine._chunks} != chunks:
            raise ValueError("样例与已有索引内容不一致，请用 --index 指定新的空目录。")
    else:
        engine.index(list(chunks.values()))

    # 一个问题仅调用一次向量接口。相同问题且前五片顺序完全相同时共享同一次生成。
    rows, requests = [], {}
    for q in questions:
        for mode, hits in zip(MODES, rankings(engine, q["question"])):
            ids = [h.chunk.chunk_id for h in hits]
            key = (q["id"], tuple(ids))
            requests[key] = (q["question"], hits)
            rows.append((key, dict(id=q["id"], mode=mode, top5=ids)))
    print(f"检索完成，共 {len(rows)} 组，需生成 {len(requests)} 次。", flush=True)
    answers = {}
    # 临时用样例清单提供 doc_id 到文件名的映射，无须读写应用资料库。
    with patch.object(qa, "_filename", files.__getitem__), ThreadPoolExecutor(4) as pool:
        jobs = {pool.submit(generate, *args): key for key, args in requests.items()}
        for job in as_completed(jobs):
            answers[jobs[job]] = job.result()  # 接口故障必须中止，不能当作拒答计分。
            if len(answers) % 10 == 0:
                print(f"问答进度 {len(answers)}/{len(jobs)}", flush=True)
    return [dict(row, answer=answers[key]) for key, row in rows]


def score(q, row, files, chunks):
    ids = row["top5"]
    if len(ids) > K or len(ids) != len(set(ids)):
        raise ValueError("候选重复或超过 5 条")
    hits = [chunks[i] for i in ids]
    answer = row["answer"]
    cites = answer["citations"]
    if type(answer["grounded"]) is not bool or not isinstance(cites, list):
        raise ValueError("问答结果格式错误")
    if not q["expected_grounded"]:
        # 仅认可系统明确的拒答消息。空文本、错误提示或附带内容均不能得分。
        ok = (answer["grounded"] is False and not cites
              and answer["text"].strip() == qa._refusal().text)
        return dict(expected_grounded=False, refusal_correct=ok, rank=None,
                    correct=None, total=None)
    if bool(cites) != answer["grounded"]:
        raise ValueError("拒答状态与引用不一致")
    matched = [(i, c) for i, c in enumerate(hits, 1) if matches(q, c, files)]
    # 锚点和引文必须同在一个达标候选里；引文自身不必重复锚点。
    # 对实际候选的来源信息仍要求完全一致，不允许把相邻页冒充原页。
    correct = sum(bool(cite["snippet"].strip()) and any(
        all(cite.get(k) == v for k, v in location(c, files).items())
        and cite["doc_type"] == c.doc_type.value and cite["snippet"] in c.text
        for _, c in matched
    ) for cite in cites)
    return dict(expected_grounded=True, refusal_correct=None,
                rank=matched[0][0] if matched else None, correct=correct, total=len(cites))


def ratio(n, d):
    return f"{n}/{d} ({100*n/d:.2f}%)" if d else "无引用"


def summary(rows):
    print("|方案|可答题 Top-5 命中率|逐条引用正确率|整题引用全对|可答题拒答数|库外拒答正确率|")
    print("|---|---:|---:|---:|---:|---:|")
    for mode in MODES:
        group = [r for r in rows if r["mode"] == mode]
        pos = [r for r in group if r["expected_grounded"]]
        neg = [r for r in group if not r["expected_grounded"]]
        hit = sum(r["rank"] is not None for r in pos)
        correct = sum(r["correct"] for r in pos)
        total = sum(r["total"] for r in pos)
        strict = sum(r["correct"] == r["total"] > 0 for r in pos)
        refused = sum(not r["answer"]["grounded"] for r in pos)
        ok = sum(r["refusal_correct"] for r in neg)
        print(f"|{mode}|{ratio(hit,len(pos))}|{ratio(correct,total)}|"
              f"{ratio(strict,len(pos))}|{refused}|{ratio(ok,len(neg))}|")
    print("拒答实测：题号 | 方案 | grounded | 引用数 | 通过 | 系统原文")
    for r in rows:
        if not r["expected_grounded"]:
            a = r["answer"]
            print(r["id"], r["mode"], json.dumps(a["grounded"]), len(a["citations"]),
                  "是" if r["refusal_correct"] else "否", a["text"], sep=" | ")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES, help="含 samples.json 的目录")
    cli.add_argument("--index", type=Path, default=OUT / "chroma35_figures",
                     help="复用指定的样例索引，空目录将调用百炼建库")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--audit", action="store_true", help="只检查题集、锚点和库外主题")
    mode.add_argument("--replay", action="store_true", help="只重算已保存的结果，不访问 API")
    args = cli.parse_args()
    questions, files, chunks, checks, digest = load_data(args.samples)
    if args.audit:
        return
    output = OUT / "results.json"
    if args.replay:
        run = read(output)
        if (run["questions"] != questions or run["files"] != files
                or run.get("corpus_sha256") != digest):
            raise ValueError("题集、文件或片段已更换，不能复用旧记录。")
        rows = run["rows"]
    else:
        rows = experiment(questions, files, chunks, args.index)
        run = dict(questions=questions, files=files, rows=rows, llm=config.LLM_MODEL,
                   chunk_count=len(chunks), figure_count=sum(isinstance(c, FigureChunk) for c in chunks.values()),
                   embedding=config.EMBED_MODEL, recall=config.RECALL_K, audit=checks,
                   weights=[config.VECTOR_WEIGHT, config.BM25_WEIGHT], corpus_sha256=digest)
    expected = [(q["id"], mode) for q in questions for mode in MODES]
    if [(r["id"], r["mode"]) for r in rows] != expected:
        raise ValueError("三组实验记录不全或次序错误。")
    by_id = {q["id"]: q for q in questions}
    for row in rows:
        row.update(score(by_id[row["id"]], row, files, chunks))
        row["sources"] = [location(chunks[i], files) for i in row["top5"]]
    if not args.replay:
        OUT.mkdir(parents=True, exist_ok=True)
        temp = output.with_suffix(".tmp")
        temp.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(output)
    print(run["embedding"], run["llm"], "每路上限", run["recall"], "权重", run["weights"])
    summary(rows)
    print("逐题明细", output)


if __name__ == "__main__":
    main()
