import os
from pathlib import Path

# 加载项目根目录 .env（无 python-dotenv 时手动解析兜底）
_env_path = Path(__file__).resolve().parent.parent / ".env"
try:
    from dotenv import load_dotenv
    load_dotenv(_env_path)
except ImportError:
    if _env_path.exists():
        for _line in _env_path.read_text(encoding="utf-8").splitlines():
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip())

# API 配置从环境变量读，禁止把 Key 写进代码提交
EMBED_API_KEY = os.getenv("EMBED_API_KEY", "")
EMBED_BASE_URL = os.getenv("EMBED_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-v4")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-flash")  # DeepSeek V4.1 Flash
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 5
RECALL_K = 20          # 混合检索召回数，重排后取 TOP_K
VECTOR_WEIGHT = 0.6    # 融合权重，评估实验可调
BM25_WEIGHT = 0.4
