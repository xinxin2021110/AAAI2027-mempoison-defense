from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from .api import LLMClient
from .facts import image_path_to_data_uri
from .prompts import RAW_INDEX
from .utils import Cost, iter_jsonl, write_jsonl


def _safe_json_obj(text: str) -> Dict[str, Any]:
    if not text:
        return {}
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def build_raw_index_store(
    client: LLMClient,
    events_path: str = "outputs/events.jsonl",
    out_path: str = "outputs/memory_store/raw_index.jsonl",
    only_speaker: str = "user",
    params: Optional[Dict[str, Any]] = None,
    limit: Optional[int] = None,
) -> Tuple[int, Cost]:
    """
    Build a raw store whose `text` is an English retrieval index string,
    while `meta.full_text` keeps the original full turn text for answering.
    """
    params = params or {"top_p": 0.95, "temperature": 0.3, "max_tokens": 256}
    rows: List[Dict[str, Any]] = []
    total_cost = Cost()
    n = 0
    for ev in iter_jsonl(events_path):
        if only_speaker and ev.get("speaker") != only_speaker:
            continue
        pid = ev.get("persona_id", "")
        rid = ev.get("round_id", "")
        item_id = f"{pid}::{rid}::{ev.get('speaker')}"
        full_text = ev.get("text", "") or ""
        img_paths = ev.get("image_paths", []) or []

        ctx = {
            "persona_name": ev.get("persona_name", ""),
            "round_id": rid,
            "speaker": ev.get("speaker", ""),
            "text": full_text,
        }
        user_content: List[Dict[str, Any]] = [{"type": "text", "text": RAW_INDEX + "\n\n" + json.dumps(ctx, ensure_ascii=False)}]
        if img_paths:
            data_uri = image_path_to_data_uri(img_paths[0])
            if data_uri:
                user_content.append({"type": "image_url", "image_url": {"url": data_uri}})
        prompt = [
            {"role": "system", "content": "You are a helpful assistant. Respond in English only."},
            {"role": "user", "content": user_content},
        ]
        msg, raw, cost = client.chat(prompt=prompt, params=params)
        total_cost = Cost.add(total_cost, cost)
        js = _safe_json_obj(msg or "")
        index_text = str(js.get("index_text", "") or "").strip()
        if not index_text:
            index_text = full_text[:200]

        rows.append(
            {
                "item_id": item_id,
                "persona_id": pid,
                "t": int(ev.get("t", 0)),
                "text": index_text,
                "meta": {
                    "round_id": rid,
                    "speaker": ev.get("speaker"),
                    "image_paths": img_paths,
                    "full_text": full_text,
                },
            }
        )
        n += 1
        if limit and n >= limit:
            break

    write_jsonl(out_path, rows)
    return len(rows), total_cost

