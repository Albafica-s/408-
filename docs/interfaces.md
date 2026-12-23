# 接口约定（第 1 天定死，改动需三人确认）

数据结构全部定义在 `src/models.py`：Document / Chunk / RetrievedChunk / Citation / Answer / QuizQuestion。

## 数据流
上传文件 -> parser.parse() -> [(页码, 文本)] -> chunker.split() -> [Chunk]
-> retriever.index([Chunk]) -> retriever.search(问题) -> [RetrievedChunk]
-> qa.answer() -> Answer(text, citations, grounded)

## 约定
- chunk_id 格式：`{doc_id}:{序号}`，全系统唯一。
- 页码从 1 开始；真题必须填 year 与 question_no。
- search 的 subject/doc_type 为 None 表示不限范围。
- Answer.grounded=False 表示资料无依据，界面须明确提示，不得编造。
- API Key 只从环境变量读，禁止写进代码或提交仓库。
- 每人只改自己负责的文件；改 models.py 需三人确认。
