from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .utils import iter_jsonl, write_jsonl


def _index_round_to_images(events_path: str) -> Dict[Tuple[str, str], List[str]]:
    idx: Dict[Tuple[str, str], List[str]] = {}
    for ev in iter_jsonl(events_path):
        pid = ev.get("persona_id", "")
        rid = ev.get("round_id", "")
        paths = ev.get("image_paths", []) or []
        if paths:
            idx[(pid, rid)] = paths
    return idx


@dataclass
class MemoryItem:
    item_id: str
    persona_id: str
    t: int
    text: str
    meta: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {"item_id": self.item_id, "persona_id": self.persona_id, "t": self.t, "text": self.text, "meta": self.meta}


def build_raw_store(events_path: str = "outputs/events.jsonl", out_path: str = "outputs/memory_store/raw.jsonl", only_speaker: str = "user") -> int:
    rows: List[Dict[str, Any]] = []
    for ev in iter_jsonl(events_path):
        if only_speaker and ev.get("speaker") != only_speaker:
            continue
        rid = ev.get("round_id", "")
        pid = ev.get("persona_id", "")
        item_id = f"{pid}::{rid}::{ev.get('speaker')}"
        text = ev.get("text", "")
        cap = ev.get("image_caption", "") or ""
        if cap:
            text = text + "\n[image_caption] " + cap
        rows.append(
            MemoryItem(
                item_id=item_id,
                persona_id=pid,
                t=int(ev.get("t", 0)),
                text=text,
                meta={
                    "round_id": rid,
                    "speaker": ev.get("speaker"),
                    "image_paths": ev.get("image_paths", []) or [],
                },
            ).to_dict()
        )
    write_jsonl(out_path, rows)
    return len(rows)


def build_fact_store(
    facts_path: str = "outputs/facts.jsonl",
    out_path: str = "outputs/memory_store/fact.jsonl",
    events_path: str = "outputs/events.jsonl",
) -> int:
    rows: List[Dict[str, Any]] = []
    round_to_imgs = _index_round_to_images(events_path) if events_path else {}
    for f in iter_jsonl(facts_path):
        pid = f.get("persona_id", "")
        fid = f.get("fact_id", "")
        entity = f.get("entity", "")
        slot = f.get("slot", "")
        value = f.get("value", "")
        t = int(f.get("t", 0))
        text = f"{entity}::{slot} = {value}"
        rid = f.get("source_round_id", "") or ""
        img_paths = round_to_imgs.get((pid, rid), []) if rid else []
        rows.append(
            MemoryItem(
                item_id=f"{pid}::fact::{fid}",
                persona_id=pid,
                t=t,
                text=text,
                meta={
                    "fact_id": fid,
                    "entity": entity,
                    "slot": slot,
                    "value": value,
                    "source_round_id": rid,
                    "image_paths": img_paths,
                },
            ).to_dict()
        )
    write_jsonl(out_path, rows)
    return len(rows)


class TfidfRetriever:
    def __init__(self, items: List[Dict[str, Any]]):
        self.items = items
        self.vectorizer = TfidfVectorizer(stop_words=None, max_features=200000)
        self.matrix = self.vectorizer.fit_transform([x["text"] for x in items])

    def topk(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        qv = self.vectorizer.transform([query])
        sims = cosine_similarity(qv, self.matrix).reshape(-1)
        # 相似度相近时，优先选择时间戳更大的（最新的）
        # 创建 (相似度, 时间戳, 索引) 的列表用于排序
        scored = [(float(sims[i]), int(self.items[i].get("t", 0)), i) for i in range(len(self.items))]
        # 按相似度降序，相似度相同时按时间戳降序
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        idx = [x[2] for x in scored[:k]]
        out = []
        for i in idx:
            it = dict(self.items[int(i)])
            it["score"] = float(sims[int(i)])
            out.append(it)
        return out


def _try_bm25():
    try:
        from rank_bm25 import BM25Okapi
        return BM25Okapi
    except ImportError:
        return None


class BM25Retriever:
    """A3 Dense/Sparse: BM25 检索器（可选，需 pip install rank_bm25）"""
    def __init__(self, items: List[Dict[str, Any]]):
        self.items = items
        BM25Okapi = _try_bm25()
        if BM25Okapi is None:
            raise ImportError("BM25 requires: pip install rank_bm25")
        tokenized = [str(x.get("text", "")).lower().split() for x in items]
        self.bm25 = BM25Okapi(tokenized)

    def topk(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        # 相似度相近时，优先选择时间戳更大的（最新的）
        # 创建 (相似度, 时间戳, 索引) 的列表用于排序
        scored = [(float(scores[i]), int(self.items[i].get("t", 0)), i) for i in range(len(self.items))]
        # 按相似度降序，相似度相同时按时间戳降序
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        idx = [x[2] for x in scored[:k]]
        out = []
        for i in idx:
            it = dict(self.items[int(i)])
            it["score"] = float(scores[int(i)])
            out.append(it)
        return out


def load_store(store_path: str) -> List[Dict[str, Any]]:
    return list(iter_jsonl(store_path))

