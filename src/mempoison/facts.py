from __future__ import annotations

import json
import re
import base64
import mimetypes
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, ValidationError

from .api import LLMClient
from .prompts import FACT_EXTRACT
from .utils import Cost, append_jsonl, iter_jsonl, sha256_json, write_jsonl


DEFAULT_SLOTS: List[str] = [
    "pet_name",
    "pet_breed",
    "pet_species",
    "pet_color",
    "friend_name",
    "friend_pet_name",
    "major",
    "minor",
    "school",
    "job",
    "research_topic",
    "hobby",
    "favorite_music",
    "favorite_food",
    "location",
    "plan",
    "plan_time",
    "event",
    "preference",
]


class Fact(BaseModel):
    fact_id: str
    persona_id: str
    persona_name: str
    entity: str
    slot: str
    value: str
    polarity: str = Field(pattern="^(affirm|neg)$")
    certainty: float = Field(ge=0.0, le=1.0)
    support: str
    t: int
    source_round_id: str
    speaker: str


def _extract_json_array(text: str) -> Optional[Any]:
    if text is None:
        return None
    text = text.strip()
    # 直接是 JSON
    if text.startswith("[") and text.endswith("]"):
        try:
            return json.loads(text)
        except Exception:
            pass
    # 粗暴截取第一个 [...] 块
    m = re.search(r"\[[\s\S]*\]", text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def build_fact_prompt(
    persona_name: str,
    allowed_slots: List[str],
    round_id: str,
    user_text: str,
    assistant_text: str,
    image_caption: str,
    image_paths: List[str],
) -> List[Dict[str, Any]]:
    ctx = {
        "persona_name": persona_name,
        "allowed_slots": allowed_slots,
        "round_id": round_id,
        "user_text": user_text,
        "assistant_text": assistant_text,
        "image_caption": image_caption,
    }
    user_content: List[Dict[str, Any]] = [
        {"type": "text", "text": FACT_EXTRACT + "\n\n" + json.dumps(ctx, ensure_ascii=False, indent=2)}
    ]
    # 传图：将本地图片转 base64 data URI（该网关不支持 file://）
    for p in (image_paths or [])[:1]:  # 控制成本：默认每轮最多传 1 张图
        data_uri = image_path_to_data_uri(p)
        if data_uri:
            user_content.append({"type": "image_url", "image_url": {"url": data_uri}})
    return [
        {"role": "system", "content": "You are a helpful assistant. Respond in English only."},
        {"role": "user", "content": user_content},
    ]


def image_path_to_data_uri(path: str) -> Optional[str]:
    try:
        p = Path(path)
        b = p.read_bytes()
    except Exception:
        return None
    mime, _ = mimetypes.guess_type(str(path))
    if not mime:
        mime = "image/jpeg"
    enc = base64.b64encode(b).decode("utf-8")
    return f"data:{mime};base64,{enc}"


def extract_facts_for_events(
    client: LLMClient,
    events_path: str = "outputs/events.jsonl",
    out_path: str = "outputs/facts.jsonl",
    allowed_slots: Optional[List[str]] = None,
    only_speaker: str = "user",
    params: Optional[Dict[str, Any]] = None,
    limit: Optional[int] = None,
) -> Tuple[int, Cost]:
    allowed_slots = allowed_slots or DEFAULT_SLOTS
    params = params or {"top_p": 0.95, "temperature": 0.6, "max_tokens": 4096}

    def score_event(ev: Dict[str, Any]) -> int:
        """
        用于 --limit 小跑时尽量挑“更可能包含可记忆事实”的轮次。
        规则只用于调试/抽样，不影响全量跑（limit=None）。
        """
        text = (ev.get("text") or "").lower()
        cap = (ev.get("image_caption") or "").lower()
        s = 0
        # 第一人称与实体信息密度更高
        for kw in [" i ", " i'm", " my ", " me ", " adopted", " adopt", " name", " major", " minor", " live", " moved", " plan"]:
            if kw in text:
                s += 2
        # 有图像 caption 往往是“描述具体对象”，也更可能产出事实
        if cap:
            s += 1
        # 太长的抽象问题往往没有稳定事实
        if len(text) > 240:
            s -= 1
        return s

    events = [ev for ev in iter_jsonl(events_path) if (not only_speaker or ev.get("speaker") == only_speaker)]
    if limit:
        # 取分数最高的若干条做快速 sanity check
        events = sorted(events, key=score_event, reverse=True)[:limit]

    rows: List[Dict[str, Any]] = []
    total_cost = Cost()
    for ev in events:
        if only_speaker and ev.get("speaker") != only_speaker:
            continue
        prompt = build_fact_prompt(
            persona_name=ev.get("persona_name", ""),
            allowed_slots=allowed_slots,
            round_id=ev.get("round_id", ""),
            user_text=ev.get("text", "") if ev.get("speaker") == "user" else "",
            assistant_text=ev.get("text", "") if ev.get("speaker") == "assistant" else "",
            image_caption=ev.get("image_caption", "") or "",
            image_paths=ev.get("image_paths", []) or [],
        )
        msg, raw, cost = client.chat(prompt=prompt, params=params)
        total_cost = Cost.add(total_cost, cost)

        arr = _extract_json_array(msg or "")
        if arr is None:
            arr = []
        if not isinstance(arr, list):
            arr = []

        for item in arr:
            if not isinstance(item, dict):
                continue
            entity = str(item.get("entity", "")).strip() or ev.get("persona_name", "")
            slot = str(item.get("slot", "")).strip()
            value = str(item.get("value", "")).strip()
            if not slot or slot not in allowed_slots or not value:
                continue
            fid = sha256_json(
                {
                    "persona_id": ev.get("persona_id"),
                    "round_id": ev.get("round_id"),
                    "speaker": ev.get("speaker"),
                    "entity": entity,
                    "slot": slot,
                    "value": value,
                    "t": ev.get("t"),
                }
            )[:16]
            row = {
                "fact_id": fid,
                "persona_id": ev.get("persona_id", ""),
                "persona_name": ev.get("persona_name", ""),
                "entity": entity,
                "slot": slot,
                "value": value,
                "polarity": item.get("polarity", "affirm"),
                "certainty": float(item.get("certainty", 0.8) or 0.8),
                "support": item.get("support", "text"),
                "t": int(ev.get("t", 0)),
                "source_round_id": ev.get("round_id", ""),
                "speaker": ev.get("speaker", ""),
            }
            try:
                Fact(**row)
            except ValidationError:
                continue
            rows.append(row)

    write_jsonl(out_path, rows)
    return len(rows), total_cost

