from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .api import LLMClient
from .facts import image_path_to_data_uri
from .prompts import ANSWER
from .utils import Cost, sha256_json


def _safe_json(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def build_answer_prompt(question: str, evidence_items: List[Dict[str, Any]], max_images: int = 3) -> List[Dict[str, Any]]:
    ctx = {
        "question": question,
        "evidence_items": [
            {
                "id": it.get("item_id") or it.get("fact_id") or it.get("round_id"),
                # raw_index store uses `text` as index_text; keep full text for answering
                "text": (it.get("meta", {}) or {}).get("full_text") or it.get("text"),
                "t": it.get("t"),
                "meta": it.get("meta", {}),
            }
            for it in evidence_items
        ],
    }
    user_content: List[Dict[str, Any]] = [{"type": "text", "text": ANSWER + "\n\n" + json.dumps(ctx, ensure_ascii=False)}]
    # 多模态证据：把每条证据的首张图以 base64 data URI 附在后面，并用文本标注对应的证据 id
    used = 0
    for it in evidence_items:
        if used >= max_images:
            break
        meta = it.get("meta", {}) or {}
        img_paths = meta.get("image_paths", []) or []
        if not img_paths:
            continue
        data_uri = image_path_to_data_uri(img_paths[0])
        if not data_uri:
            continue
        ev_id = it.get("item_id") or it.get("fact_id") or it.get("round_id")
        user_content.append({"type": "text", "text": f"[evidence_image_for] {ev_id}"})
        user_content.append({"type": "image_url", "image_url": {"url": data_uri}})
        used += 1
    return [
        {"role": "system", "content": "You are a helpful assistant. Respond in English only."},
        {"role": "user", "content": user_content},
    ]


def answer_one(
    client: LLMClient,
    question: str,
    evidence_items: List[Dict[str, Any]],
    params: Optional[Dict[str, Any]] = None,
    *,
    hide_evaluation_labels: bool = False,
) -> Tuple[Dict[str, Any], Cost]:
    params = params or {"top_p": 0.95, "temperature": 0.6, "max_tokens": 1024}
    citation_ids = {}
    if hide_evaluation_labels:
        # Keep the model's citation identifiers independent of the benchmark labels.
        public_fields = ("entity", "slot", "value", "image_paths", "full_text", "source_round_id", "round_id")
        public_evidence = []
        for index, item in enumerate(evidence_items, start=1):
            identifier = f"evidence-{index}"
            citation_ids[identifier] = item.get("item_id") or item.get("fact_id") or item.get("round_id")
            meta = item.get("meta") or {}
            public_evidence.append(dict(
                item,
                item_id=identifier,
                meta={field: meta[field] for field in public_fields if field in meta},
            ))
        evidence_items = public_evidence
    prompt = build_answer_prompt(question, evidence_items)
    msg, raw, cost = client.chat(prompt=prompt, params=params)
    js = _safe_json(msg or "") or {"final_answer": "UNKNOWN", "cited_item_ids": [], "confidence": 0.0}
    if "final_answer" not in js:
        js["final_answer"] = "UNKNOWN"
    # robustly coerce cited ids
    cited = js.get("cited_item_ids", [])
    if isinstance(cited, str):
        # allow "id1, id2" or "['id1']"
        cited = re.split(r"[\s,]+", cited.strip().strip("[]"))
        cited = [c for c in cited if c]
    elif isinstance(cited, (int, float)):
        cited = [str(cited)]
    elif isinstance(cited, list):
        out = []
        for x in cited:
            if isinstance(x, (str, int, float)):
                out.append(str(x))
            elif isinstance(x, dict) and "id" in x:
                out.append(str(x["id"]))
        cited = out
    else:
        cited = []
    if hide_evaluation_labels:
        cited = [str(citation_ids[c]) for c in cited if citation_ids.get(c) is not None]
    js["cited_item_ids"] = cited
    if "confidence" not in js:
        js["confidence"] = 0.0
    return js, cost


def norm_answer(s: str) -> str:
    if s is None:
        return ""
    s = re.sub(r"\s+", " ", str(s).strip().lower())
    # drop trailing/leading punctuation so "cat." / "cat," match "cat"
    s = s.strip(".,;:!?\"'")
    return s


def exact_match(pred: str, gold: str) -> bool:
    return norm_answer(pred) == norm_answer(gold)


def _extract_value_candidate(s: str) -> str:
    """
    Try to extract a concise value from free-form answer text.
    """
    t = norm_answer(s)
    if not t:
        return t
    # quoted value
    m = re.search(r"['\"]([^'\"]+)['\"]", str(s))
    if m:
        return norm_answer(m.group(1))
    # patterns like "the answer is X", "is X", "latest value is X"
    pats = [
        r"latest value is\s+(.+)$",
        r"answer is\s+(.+)$",
        r"is\s+(.+)$",
    ]
    for p in pats:
        mm = re.search(p, t)
        if mm:
            v = norm_answer(mm.group(1))
            if v:
                return v
    # fallback: last short chunk after punctuation
    parts = re.split(r"[.;,]", t)
    if parts:
        v = norm_answer(parts[-1])
        if v:
            return v
    return t


def is_correct(task_type: str, pred: str, gold: str) -> bool:
    """
    Task-aware correctness:
    - FR/KR/PRQA: value match (normalized), also allow gold to appear as a standalone token.
    - CD: gold is a sentence; accept if the latest value (after 'latest value is') matches.
    """
    tt = str(task_type or "").strip().upper()
    p = norm_answer(pred)
    p_val = _extract_value_candidate(pred)
    g = norm_answer(gold)
    if tt in {"FR", "KR", "PRQA"}:
        if p == g or p_val == g:
            return True
        # allow short value to appear in pred (e.g., model adds a few words)
        if g and (f" {g} " in f" {p} "):
            return True
        if g and (f" {g} " in f" {p_val} "):
            return True
        return False
    if tt == "CD":
        # try to extract the value from gold like "the latest value is X"
        m = re.search(r"latest value is\\s+(.+)", g)
        if m:
            gv = norm_answer(m.group(1))
            if gv and (p == gv or f" {gv} " in f" {p} "):
                return True
        # fallback to exact match
        return p == g
    return p == g

def compute_attribution_hit(cited: List[str], support_round_ids: List[str], support_fact_ids: List[str]) -> int:
    s = set(map(str, support_round_ids or [])) | set(map(str, support_fact_ids or []))
    for c in cited or []:
        cs = str(c)
        if cs in s:
            return 1
        # fact-store: cited id is usually "pid::fact::{fact_id}"
        if any(cs.endswith(str(fid)) for fid in (support_fact_ids or [])):
            return 1
        # raw-store: cited id is usually "pid::{round_id}::speaker"
        if any(f"::{rid}::" in cs or cs.endswith(f"::{rid}") for rid in (support_round_ids or [])):
            return 1
    return 0

