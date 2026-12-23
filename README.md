# 408 研习室

面向 408 考研复习的智能资料问答与练习生成系统。导入自己的课件、笔记和历年真题后，可以按科目提问，展开引用核对原文，再按知识点查真题或生成练习。

![操作系统问答示例，展开引用可查看进程管理课件第 40 页](docs/screenshots/04-问答与展开引用.png)

## 第一次启动

在本目录（含 `src/` 和 `docker-compose.yml`）执行命令。两种启动方式共用一份配置，资料库各自独立。

### 1. 配置密钥

已有 `.env` 时保留原文件。首次使用可在 PowerShell 执行以下命令，或手动复制 `.env.example` 为 `.env`。

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

用编辑器填写 `.env`，默认地址与模型已在模板中给出。

| 变量 | 服务 | 何时调用 |
|---|---|---|
| `EMBED_API_KEY` | 阿里云百炼 `text-embedding-v4` | 全库建索引、问题向量化 |
| `LLM_API_KEY` | DeepSeek `deepseek-flash` | 问答、练习、总结、错题归因 |

空密钥可启动界面和运行离线测试。取消“同时建立索引”即可仅做本地解析和预览。建索引会向百炼发送全库文本片段，生成时会向 DeepSeek 发送问题和检索到的片段，可能产生费用。请只导入有权使用并允许发送给相应服务的资料。不要提交、打包或截图分享 `.env`。

### 2. 用 Docker Compose 启动

启动 Docker Desktop 的 Linux 容器引擎，或使用安装了 Compose 的 Docker Engine。首次构建需要联网下载基础镜像和 Python 依赖。

```sh
docker compose up
```

打开 [http://127.0.0.1:8501](http://127.0.0.1:8501)。服务仅绑定本机。首次进入资料库为空，示例截图中的课件和真题需要自行导入。

| 操作 | 命令 |
|---|---|
| 后台启动并等待健康检查通过 | `docker compose up -d --wait` |
| 更新代码或依赖后重新构建 | `docker compose up -d --build --wait` |
| 修改密钥后重新载入配置 | `docker compose up -d --force-recreate --wait` |
| 查看状态与最近日志 | `docker compose ps` 和 `docker compose logs --tail 50 app` |
| 停止并保留资料 | `docker compose down` |

若 8501 已被占用，在 `.env` 增加 `APP_PORT=8502`，重新启动并访问 8502。容器将 SQLite 资料库和 Chroma 索引保存在命名卷 `library`（挂载到 `/app/data`）。`docker compose down -v` 会删除卷和其中的资料。

### 也可以直接用 Python 启动

以下命令适用于 Windows PowerShell 和 Python 3.12。macOS / Linux 可用 `python3.12` 建立虚拟环境，随后将解释器路径换成 `.venv/bin/python`。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run src/app.py --server.address=127.0.0.1
```

本地运行会写入项目下的 `data/library.db` 和 `data/chroma/`。切换到容器时，宿主机的资料库不会自动导入。系统仅保存解析结果、元数据和索引，请自行保留原文件。

## 从导入到练习

1. 打开“资料导入与管理”，上传 PDF、PPTX 或 TXT。同一批文件使用相同的科目、类型和真题年份。真题要标年份，题号由正文识别。遇到图片页，请先核对原图及已有图注。
2. 勾选“同时建立索引”，点击“导入资料”。批量准备不同科目的资料时，可先取消勾选，全部导入后统一点“重建索引”。确认页面显示“索引已就绪”。修改资料信息后按页面提示重建。
3. 到“智能问答”选择科目。例如在已导入含进程调度内容的操作系统课件时，问“进程调度分为哪三个层次？”。展开引用，逐条核对文件名、页码与原文。可再问“今年考研报名人数是多少？”检查资料外拒答。需要保留对话时，在当前会话导出 Markdown。
4. 到“真题溯源”查找已导入的真题。结果显示原页、年份、题号与题型。题型根据原题中的标注、选项或小问结构识别，线索不足时显示“题型未识别”。到“练习生成”选择科目和章节，查看答案、解析与出处。也可生成知识点总结，或把做错的题目粘贴到“错题归因”。

## 压缩包交接与试用

解压到空目录，进入含本文件的项目目录，按上文配置自己的密钥。组内通过压缩包同步版本，不要覆盖已有的个人配置、资料库或索引。包中提供自编的 `data/栈与队列笔记.txt`，可选“数据结构”和“笔记”导入，建索引后提问“栈和队列的取出顺序有什么区别？”。没有密钥时可验证导入、预览、管理与离线测试。

四科评估资料的文件名、年份和来源见 [data/SOURCES.md](data/SOURCES.md) 与 [data/samples.json](data/samples.json)。源码包不捆绑第三方课件、真题正文、个人资料库、历史模型返回或密钥。需要复核 35 题时，另行准备清单中的完整资料，在项目根目录执行 `python tests/run_eval.py --samples data --audit`。

## 界面截图

以下为真实 API 联调时的页面，保存在 [docs/screenshots/](docs/screenshots/)。该次演示使用补录前的 14 份、287 片，最新评估使用 14 份、294 片。

| 页面 | 可核对内容 |
|---|---|
| 资料导入与管理 | [资料库与索引状态](docs/screenshots/02-资料库.png) · [原文预览](docs/screenshots/03-原文预览.png) |
| 智能问答 | [展开引用](docs/screenshots/04-问答与展开引用.png) · [历史与拒答](docs/screenshots/05-历史与拒答.png) |
| 真题溯源 | [年份、题号与原题](docs/screenshots/06-真题溯源.png) |
| 练习生成 | [题目、答案与解析](docs/screenshots/07-练习与解析.png) |
| 知识点总结 | [要点与易错点](docs/screenshots/08-知识点总结.png) |
| 错题归因 | [知识点与复习建议](docs/screenshots/09-错题归因.png) |

## 操作系统课件的图片页

导入与样例文件名、文件内容一致的操作系统课件时，应用会为《进程管理》第 21 页及《内存管理》第 19、24、34、37、38、44、51、81 页各补一段图注。图注在 [figure_captions.py](src/figure_captions.py) 中维护。仅补无正文的指定页，不做 OCR。预览、引用及问答导出中标有“人工补录”，需要核对细节时请查看原 PDF 对应物理页。

图注随原资料保存、重建索引或删除。在其他机器或 Docker 的空库中，须导入相同版本的两份课件。评估脚本按相同规则添加图注。12 月 23 日复测使用 14 份资料、285 片正文与 9 片图注。

## 测试与评估

启动容器后执行第一条命令。若已激活本地虚拟环境，执行第二条即可。

```sh
docker compose exec app python -m pytest -q -p no:cacheprovider
python -m pytest -q
```

项目内测试覆盖解析、切分、混合检索和 Streamlit 交互，使用临时目录，无需 API 密钥。检索测试使用固定向量和真实的 Chroma、jieba、BM25，覆盖双路召回、加权排序、科目与类型过滤、重启恢复及建库失败回退。

[35 题评估报告](docs/eval_report.md)记录纯向量、纯 BM25 和混合检索的真实 API 实验。混合检索在 31 道可答题中命中 30 题，逐条引用正确 49/52，整题引用全对 26/31，另有 4/4 道库外题正确拒答。前五片中须有同一片满足文件名相同、页码相差不超过 1 页且正文含完整锚点。题集见 [tests/eval_set.json](tests/eval_set.json)。

在项目根目录运行。默认样例目录为 `data/`，包含 14 份资料和 `samples.json`。第一条仅核查题集，第二条用已保存的 `data/eval/results.json` 离线复算，第三条调用真实接口并更新该文件。重测前请备份已有结果。

```sh
python tests/run_eval.py --audit
python tests/run_eval.py --replay
python tests/run_eval.py
```

## 模块与关键参数

| 负责人 | 代码 | 工作原理 |
|---|---|---|
| A | `parser.py`、`chunker.py`、`app.py` | 保留原页码与大题号，目标每片 500 字，同页同题连续片重叠 50 字。整页短正文及真题按原边界保留。Streamlit 管理资料、索引和会话。 |
| B | `embedder.py`、`retriever.py`、`tests/run_eval.py` | 每批最多 10 条，向量维度 1024。向量和 BM25 各召回最多 20 条，各自按最高分归一化，按 0.6 和 0.4 加权，默认返回前 5 条。 |
| C | `qa.py` | 只使用检索片段生成内容，本地校验引用与原文。证据不足时拒答，真题溯源限定资料类型。 |
| 共同 | 系统测试、报告、汇报 PPT 与演示视频 | 依据实测记录准备交付和答辩。 |

参数见 [src/config.py](src/config.py)，数据结构与签名见 [src/models.py](src/models.py) 和 [接口约定](docs/interfaces.md)。变更公共接口前需三人确认。
