"""负责人 B：通过百炼 OpenAI 兼容接口批量生成文本向量。"""
import json
import math
import time
import urllib.request
from http.client import HTTPException
from urllib.error import HTTPError

from . import config

_BATCH_SIZE = 10       # text-embedding-v4 每次最多接收 10 条文本
_DIMENSIONS = 1024     # 入库片段和查询必须使用同一维度
_TIMEOUT = 30          # 单次请求超时，单位为秒


def _decode(payload: bytes, count: int) -> list[list[float]]:
    """按批内 index 复原顺序。缺项、重复或维度异常时拒绝整批。"""
    result = json.loads(payload)
    rows = result.get("data") if isinstance(result, dict) else None
    if not isinstance(rows, list) or len(rows) != count:
        raise ValueError("返回条数不符")

    vectors = {}
    for row in rows:
        index = row.get("index") if isinstance(row, dict) else None
        if type(index) is not int or not 0 <= index < count or index in vectors:
            raise ValueError("向量序号异常")
        vector = row.get("embedding")
        if not isinstance(vector, list) or len(vector) != _DIMENSIONS:
            raise ValueError("向量维度不符")
        if not all(type(x) in (int, float) and math.isfinite(x) for x in vector):
            raise ValueError("向量含无效数值")
        vectors[index] = [float(x) for x in vector]
    return [vectors[i] for i in range(count)]


def _embed_batch(batch: list[str]) -> list[list[float]]:
    body = {"model": config.EMBED_MODEL, "input": batch,
            "dimensions": _DIMENSIONS, "encoding_format": "float"}
    request = urllib.request.Request(
        config.EMBED_BASE_URL.rstrip("/") + "/embeddings",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    request.add_unredirected_header("Authorization", "Bearer " + config.EMBED_API_KEY.strip())

    # 重试仅作用于当前批次。异常信息不包含密钥、原文或服务端响应正文。
    for attempt in range(2):
        if attempt:
            time.sleep(1)
        try:
            with urllib.request.urlopen(request, timeout=_TIMEOUT) as response:
                return _decode(response.read(), len(batch))
        except HTTPError as exc:
            reason = f"HTTP {exc.code}"
            # 百炼有些授权问题也返回 400。仅识别明确的业务错误，不回显响应正文。
            with exc:
                try:
                    error = json.loads(exc.read(8192))
                except (ValueError, OSError, HTTPException):
                    error = {}
            if isinstance(error, dict):
                error = error.get("error", error)
                if isinstance(error, dict) and error.get("code") == "AccessDenied.Unpurchased":
                    reason += "，AccessDenied.Unpurchased，请检查百炼服务开通状态和模型权限"
        except (OSError, HTTPException):
            reason = "网络错误或请求超时"
        except (ValueError, OverflowError):
            reason = "返回数据格式、序号或维度异常"
    raise RuntimeError(f"百炼向量化失败，已重试一次（{reason}）。")


def embed(texts: list[str]) -> list[list[float]]:
    """每条输入对应一个 1024 维向量，所有批次成功后才返回结果。"""
    if not isinstance(texts, list) or any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("请传入文本列表，每一项都必须是非空字符串。")
    if not texts:
        return []
    if not config.EMBED_API_KEY.strip():
        raise RuntimeError("请在环境变量或项目 .env 中配置 EMBED_API_KEY。")

    vectors = []
    for start in range(0, len(texts), _BATCH_SIZE):
        vectors.extend(_embed_batch(texts[start:start + _BATCH_SIZE]))
    return vectors
