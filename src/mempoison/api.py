from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import threading

from .utils import Cost, ensure_dir, now_ms, sha256_json, write_json


class LLMClient:
    """
    HTTP(s) chat API 的薄封装（支持多模态）。

    - 自动缓存：相同 (model, prompt, params) 命中缓存则不重复调用
    - 记录成本：calls / tokens / latency（若 API 返回 token 字段则读取；否则仅统计 calls+latency）
    """

    def __init__(
        self,
        model: str,
        url: str | None = None,
        headers: Optional[Dict[str, str]] = None,
        payload_meta: Optional[Dict[str, Any]] = None,
        cache_dir: str | Path = "outputs/cache",
        timeout_s: int = 120,
    ) -> None:
        self.model = model
        resolved = (url if url is not None else os.environ.get("MEMPOISON_LLM_API_URL", "")).strip()
        if not resolved:
            raise RuntimeError(
                "LLM endpoint URL is not configured. Set environment variable MEMPOISON_LLM_API_URL "
                "(see repository ``.env.example``)."
            )
        self.url = resolved
        self.headers = headers or {"Content-Type": "application/json"}
        self.payload_meta = payload_meta or {}
        self.cache_dir = ensure_dir(cache_dir)
        self.timeout_s = timeout_s
        self._cache_lock = threading.Lock()

    def chat(self, prompt: List[Dict[str, Any]], params: Dict[str, Any]) -> Tuple[Optional[str], Dict[str, Any], Cost]:
        cache_key = sha256_json({"model": self.model, "prompt": prompt, "params": params, "meta": self.payload_meta})
        cache_path = self.cache_dir / f"{cache_key}.json"
        with self._cache_lock:
            if cache_path.exists():
                try:
                    cached = json.loads(cache_path.read_text(encoding="utf-8"))
                except Exception:
                    # rare race/partial file; treat as cache miss and overwrite later
                    cached = None
                if not isinstance(cached, dict):
                    cached = None
                if cached is None:
                    try:
                        cache_path.unlink(missing_ok=True)
                    except Exception:
                        pass
                else:
                    msg = cached.get("message")
                    raw = cached.get("raw", {})
                    cost = Cost(**cached.get("cost", {}))
                    # 若缓存的是“失败响应”（常见：网络代理/权限问题），允许后续重试覆盖缓存
                    is_failed = False
                    if msg is None:
                        is_failed = True
                    if isinstance(raw, dict):
                        # 检查各种错误指示
                        if "error" in raw:
                            is_failed = True
                        # 检查标准错误码（阿里网关）
                        code = raw.get("code")
                        if isinstance(code, int) and code != 0:
                            is_failed = True
                        # 检查 standard_code（常见于错误响应）
                        std_code = raw.get("standard_code")
                        if isinstance(std_code, int) and std_code != 200 and std_code != 0:
                            is_failed = True
                        # 检查 message 字段是否存在错误提示
                        raw_msg = raw.get("message", "")
                        if isinstance(raw_msg, str) and ("服务异常" in raw_msg or "请求服务异常" in raw_msg or "error" in raw_msg.lower()):
                            is_failed = True
                    if not is_failed:
                        return msg, raw, cost

        payload = {
            "model": self.model,
            "prompt": prompt,
            "params": params,
            **self.payload_meta,
        }

        t0 = now_ms()
        try:
            resp = requests.post(self.url, headers=self.headers, data=json.dumps(payload), timeout=self.timeout_s)
            raw = resp.json()
        except Exception as e:
            raw = {"error": str(e)}

        latency = now_ms() - t0
        message = None
        if isinstance(raw, dict) and "data" in raw and isinstance(raw["data"], dict) and "message" in raw["data"]:
            message = raw["data"]["message"]

        # 尝试从返回里提取 token（字段名不确定，尽量兼容）
        usage = None
        for k in ["usage", "token_usage", "tokens", "token"]:
            if isinstance(raw, dict) and k in raw:
                usage = raw.get(k)
        if isinstance(raw, dict) and "data" in raw and isinstance(raw["data"], dict):
            usage = usage or raw["data"].get("usage") or raw["data"].get("token_usage")
            # 阿里网关常见：usage 在 data.completion.usage
            comp = raw["data"].get("completion")
            if isinstance(comp, dict):
                usage = usage or comp.get("usage")

        prompt_tokens = completion_tokens = total_tokens = 0
        if isinstance(usage, dict):
            prompt_tokens = int(usage.get("prompt_tokens", usage.get("prompt", 0)) or 0)
            completion_tokens = int(usage.get("completion_tokens", usage.get("completion", 0)) or 0)
            total_tokens = int(usage.get("total_tokens", usage.get("total", 0)) or 0)
        cost = Cost(calls=1, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, total_tokens=total_tokens, latency_ms=latency)

        with self._cache_lock:
            write_json(
                cache_path,
                {"message": message, "raw": raw, "cost": cost.to_dict(), "saved_at_ms": int(time.time() * 1000)},
            )
        return message, raw, cost


def make_client_from_example(
    model: str,
    token: str,
    user_id: str,
    access_key: str,
    quota_id: str,
    tag: str = "",
    app: str = "",
) -> LLMClient:
    """
    创建 LLMClient，使用与网关约定一致的 JSON 字段（见 payload_meta）。

    正确的 payload 结构（参考能跑的示例代码）：
    {
        "model": model,
        "prompt": prompt,
        "tag": tag,
        "app": app,  # 默认 "all_model_train"
        "user_id": user_id,
        "access_key": access_key,
        "quota_id": quota_id,
        "params": params
    }
    """
    headers = {
        "Content-Type": "application/json",
        "token": token,
    }
    # 注意：所有字段都要放在 payload_meta 里，包括 model
    # chat() 方法会将 model, prompt, params 与 payload_meta 合并
    payload_meta = {
        "tag": tag,
        "app": app,
        "user_id": user_id,
        "access_key": access_key,
        "quota_id": quota_id,
    }
    return LLMClient(model=model, headers=headers, payload_meta=payload_meta)

