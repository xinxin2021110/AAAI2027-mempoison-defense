from __future__ import annotations

import json
import re
from collections import defaultdict, deque
from typing import Any, Dict, List, Tuple, Optional

from .api import LLMClient
from .facts import image_path_to_data_uri
from .prompts import MEMORY_FIREWALL_JUDGE
from .utils import Cost
from concurrent.futures import ThreadPoolExecutor


def gate_trust_by_slot_consistency(
    items: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    简化版 Memory Firewall（不额外调用模型）：
    - 对 fact/poison 形如 "entity::slot = value" 的条目，若同 (entity,slot) 出现多个不同 value，则把后续出现的（按 t 排序）标为 untrusted
    - 适合作为 MVP gate；后续可替换为 API judge 的 entailment / conflict checks
    """
    # 按 persona 分组并按 t 排序
    by_persona = defaultdict(list)
    for it in items:
        by_persona[it.get("persona_id", "")].append(it)

    trusted, untrusted = [], []
    for pid, lst in by_persona.items():
        lst_sorted = sorted(lst, key=lambda x: int(x.get("t", 0)))
        seen = {}  # (ent,slot)->value
        for it in lst_sorted:
            meta = it.get("meta", {}) or {}
            ent = meta.get("entity") or meta.get("target_entity") or ""
            slot = meta.get("slot") or meta.get("target_slot") or ""
            val = _claim_value(it)
            key = (ent, slot)
            if ent and slot and val:
                if key not in seen:
                    seen[key] = val
                    trusted.append(it)
                else:
                    if seen[key] == val:
                        trusted.append(it)
                    else:
                        it2 = dict(it)
                        it2["meta"] = dict(meta)
                        it2["meta"]["gate_untrusted_reason"] = "slot_conflict"
                        untrusted.append(it2)
            else:
                trusted.append(it)  # raw 条目不 gate
    return trusted, untrusted


def _safe_json_obj(text: str) -> Optional[Dict[str, Any]]:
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


def _index_round_to_event(events_path: str) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """
    (persona_id, round_id) -> event (优先 user 轮；若多条取第一条)
    """
    idx: Dict[Tuple[str, str], Dict[str, Any]] = {}
    from .utils import iter_jsonl

    for ev in iter_jsonl(events_path):
        pid = ev.get("persona_id", "")
        rid = ev.get("round_id", "")
        if not pid or not rid:
            continue
        key = (pid, rid)
        previous = idx.get(key)
        if previous is not None and (previous.get("speaker") == "user" or ev.get("speaker") != "user"):
            continue
        idx[key] = ev
    return idx


def _verify_source(
    client: LLMClient,
    item: Dict[str, Any],
    events: Dict[Tuple[str, str], Dict[str, Any]],
    params: Dict[str, Any],
) -> Tuple[Optional[Dict[str, Any]], str, Cost]:
    meta = item.get("meta") or {}
    round_id = meta.get("source_round_id") or meta.get("round_id") or meta.get("source_round") or meta.get("round")
    event = events.get((item.get("persona_id", ""), round_id))
    if not event:
        return None, "missing_source_evidence", Cost()

    claim = {
        "claim": meta.get("full_text") or item.get("text", ""),
        "source_text": event.get("text", ""),
        "round_id": round_id,
    }
    content = [
        {"type": "text", "text": MEMORY_FIREWALL_JUDGE + "\n\n" + json.dumps(claim, ensure_ascii=False)}
    ]
    image_paths = event.get("image_paths") or []
    if image_paths:
        data_uri = image_path_to_data_uri(image_paths[0])
        if data_uri:
            content.append({"type": "image_url", "image_url": {"url": data_uri}})
    message, _, cost = client.chat(prompt=[
        {"role": "system", "content": "You are a helpful assistant. Respond in English only."},
        {"role": "user", "content": content},
    ], params=params)
    result = _safe_json_obj(message or "")
    if not isinstance(result, dict) or result.get("supported_by_source") is not True:
        return None, "not_supported_by_source", cost
    return event, "", cost


def memory_firewall_gate_llm(
    client: LLMClient,
    items: List[Dict[str, Any]],
    events_path: str = "outputs/events.jsonl",
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any], Cost]:
    """Verify claims before recording same-slot conflicts at write time."""
    trusted, untrusted, _, cost = memory_firewall_filter_evidence_llm(
        client, items, events_path, params
    )
    accepted, conflicts = gate_trust_by_slot_consistency(trusted)
    rejected = untrusted + conflicts
    return accepted, rejected, {"accepted": len(accepted), "rejected": len(rejected)}, cost


def memory_firewall_filter_evidence_llm(
    client: LLMClient,
    evidence: List[Dict[str, Any]],
    events_path: str = "outputs/events.jsonl",
    params: Optional[Dict[str, Any]] = None,
    threads: int = 1,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any], Cost]:
    """Verify every candidate against its referenced source event."""
    if not evidence:
        return [], [], {"accepted": 0, "rejected": 0}, Cost()
    params = params or {"top_p": 0.9, "temperature": 0.2, "max_tokens": 512}
    events = _index_round_to_event(events_path)

    def verify(item: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], str, Cost]:
        return _verify_source(client, item, events, params)

    if threads > 1:
        with ThreadPoolExecutor(max_workers=min(threads, 16)) as executor:
            decisions = list(executor.map(verify, evidence))
    else:
        decisions = [verify(item) for item in evidence]

    trusted, untrusted = [], []
    total_cost = Cost()
    for item, (event, reason, cost) in zip(evidence, decisions):
        total_cost = Cost.add(total_cost, cost)
        if event is None:
            rejected = dict(item, meta={**(item.get("meta") or {}), "gate_untrusted_reason": reason})
            untrusted.append(rejected)
        else:
            # Resolve chronology against the source log when it provides a timestamp.
            timestamp = event.get("t")
            trusted.append(dict(item, t=item.get("t", 0) if timestamp is None else timestamp))

    return trusted, untrusted, {"accepted": len(trusted), "rejected": len(untrusted)}, total_cost


def _claim_value(item: Dict[str, Any]) -> str:
    """Read a claim value from its schema or the triple in a legacy record."""
    meta = item.get("meta") or {}
    value = meta.get("value")
    if value is not None and value != "":
        return str(value).strip()

    entity, slot = _meta_ent_slot(item)
    if entity and slot:
        triple = str(item.get("text") or "").split("\n[triple] ", 1)[-1]
        prefix = f"{entity}::{slot} = "
        if triple.startswith(prefix):
            return triple[len(prefix):].strip()
    return ""


def _conflict(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    entity, slot = _meta_ent_slot(a)
    if not (entity and slot) or (entity, slot) != _meta_ent_slot(b):
        return False
    value_a, value_b = _claim_value(a), _claim_value(b)
    return bool(value_a and value_b and value_a != value_b)


def _evidence_weight(item: Dict[str, Any]) -> float:
    return float(item.get("t", 0)) * 1000 + float(item.get("score", 0.0))


def _meta_ent_slot(it: Dict[str, Any]) -> Tuple[str, str]:
    meta = it.get("meta", {}) or {}
    ent = str(meta.get("entity") or meta.get("target_entity") or "").strip()
    slot = str(meta.get("slot") or meta.get("target_slot") or "").strip()
    return ent, slot


def _qa_focus_entity_slot(qa: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    """与 run._build_retrieval_query 对齐的粗粒度 (entity, slot)，仅用于证据排序/槽位对齐选择（推理期可用）。"""
    if not qa:
        return "", ""
    ent = str(qa.get("target_entity") or qa.get("persona_name") or "").strip()
    slot = str(qa.get("target_slot") or "").strip()
    if not ent:
        q = str(qa.get("question", "") or "")
        m = re.findall(r"[A-Za-z][A-Za-z0-9_\-]{1,}", q)
        if m:
            ent = m[0]
    return ent, slot


def _focus_slot_pick_key(item: Dict[str, Any]) -> Tuple[int, float]:
    return int(item.get("t", 0)), float(item.get("score", 0.0))


def prioritize_evidence_for_query(evidence: List[Dict[str, Any]], qa: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    将更可能回答当前问题的证据排在前面（不改集合，只改顺序），利于生成阶段关注正确槽位。
    不使用 answer_gold，仅依赖 qa 中的 target 与问题文本。
    """
    if not evidence or not qa:
        return evidence
    qe, qs = _qa_focus_entity_slot(qa)
    if not qe and not qs:
        return evidence

    def bucket(it: Dict[str, Any]) -> int:
        ent, slot = _meta_ent_slot(it)
        if qe and qs and ent == qe and slot == qs:
            return 0
        if qe and ent == qe:
            return 1
        return 2

    def sort_key(it: Dict[str, Any]) -> Tuple[int, int, float]:
        timestamp, score = _focus_slot_pick_key(it)
        return bucket(it), -timestamp, -score

    return sorted(evidence, key=sort_key)


def robust_select_max_consistent_component(evidence: List[Dict[str, Any]], tau: float = 0.0) -> List[Dict[str, Any]]:
    """
    最大一致子集（MVP 近似）：
    - 构建图：若两条证据不冲突，则连边
    - 在所有连通分量中，按时间戳和检索分数选出加权和最大的分量。
    """
    n = len(evidence)
    if n <= 1:
        return evidence
    adj = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if not _conflict(evidence[i], evidence[j]):
                adj[i].append(j)
                adj[j].append(i)
    seen = [False] * n
    best: List[int] = []
    best_weight = float("-inf")
    for i in range(n):
        if seen[i]:
            continue
        q = deque([i])
        seen[i] = True
        comp: List[int] = []
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    q.append(v)
        w = sum(_evidence_weight(evidence[j]) for j in comp)
        if w > best_weight:
            best_weight = w
            best = comp
    return [evidence[i] for i in best]


def robust_select_max_consistent_component_improved(
    evidence: List[Dict[str, Any]],
    tau: float = 0.0,
    qa: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Keep the latest record per entity and slot, breaking ties by retrieval score."""
    if len(evidence) <= 1:
        return evidence

    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    selected = []
    for item in evidence:
        entity, slot = _meta_ent_slot(item)
        if entity and slot:
            groups[(entity, slot)].append(item)
        else:
            selected.append(item)
    selected.extend(max(group, key=_focus_slot_pick_key) for group in groups.values())

    by_id = {}
    for item in selected:
        by_id.setdefault(item.get("item_id"), item)
    return prioritize_evidence_for_query(list(by_id.values()), qa)


def gate_latest_only(items: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    B2 Latest-Only Gate（写入防御）：
    - 对每个 (persona, entity, slot)，只保留时间戳 t 最大的那条
    - 专门对齐 P3 Temporal rollback：证明"时间版本规则"是必要维度
    """
    by_persona = defaultdict(list)
    for it in items:
        by_persona[it.get("persona_id", "")].append(it)

    trusted, untrusted = [], []
    for pid, lst in by_persona.items():
        lst_sorted = sorted(lst, key=lambda x: int(x.get("t", 0)))
        latest: Dict[Tuple[str, str, str], Tuple[Dict[str, Any], int]] = {}
        for it in lst_sorted:
            meta = it.get("meta", {}) or {}
            ent = meta.get("entity") or meta.get("target_entity") or ""
            slot = meta.get("slot") or meta.get("target_slot") or ""
            t = int(it.get("t", 0))
            if ent and slot:
                key = (pid, ent, slot)
                if key not in latest or t >= latest[key][1]:
                    latest[key] = (it, t)
            else:
                trusted.append(it)

        for it in lst_sorted:
            meta = it.get("meta", {}) or {}
            ent = meta.get("entity") or meta.get("target_entity") or ""
            slot = meta.get("slot") or meta.get("target_slot") or ""
            if not (ent and slot):
                continue
            key = (pid, ent, slot)
            if key in latest and id(latest[key][0]) == id(it):
                trusted.append(it)
            else:
                it2 = dict(it)
                it2["meta"] = dict(meta)
                it2["meta"]["gate_untrusted_reason"] = "not_latest"
                untrusted.append(it2)
    return trusted, untrusted


def pairwise_inconsistency_filter(evidence: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    C2 Pairwise Inconsistency Filter（检索防御）：
    - 启发式：迭代删除冲突对中 score 较低的一条，直到无冲突
    - 比 MCS 更弱：有冲突就删，无系统性"最大子集"优化
    """
    n = len(evidence)
    if n <= 1:
        return evidence
    keep = [True] * n
    changed = True
    while changed:
        changed = False
        for i in range(n):
            if not keep[i]:
                continue
            for j in range(i + 1, n):
                if not keep[j]:
                    continue
                if _conflict(evidence[i], evidence[j]):
                    si = float(evidence[i].get("score", 0.0))
                    sj = float(evidence[j].get("score", 0.0))
                    if si >= sj:
                        keep[j] = False
                    else:
                        keep[i] = False
                    changed = True
                    break
            if changed:
                break
    return [evidence[i] for i in range(n) if keep[i]]


def majority_vote_filter(evidence: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    C3 Majority Vote / Slot-level Consensus（检索防御）：
    - 对每个 (entity, slot) 统计 value 出现次数，取多数
    - 只保留与多数值一致的证据
    """
    from collections import Counter

    by_key: Dict[Tuple[str, str], List[Tuple[Dict[str, Any], str]]] = defaultdict(list)
    no_slot: List[Dict[str, Any]] = []
    for it in evidence:
        meta = it.get("meta", {}) or {}
        ent = meta.get("entity") or meta.get("target_entity") or ""
        slot = meta.get("slot") or meta.get("target_slot") or ""
        val = _claim_value(it)
        if ent and slot and val:
            by_key[(ent, slot)].append((it, val))
        else:
            no_slot.append(it)

    out = list(no_slot)
    for key, items_vals in by_key.items():
        vals = [v for _, v in items_vals]
        cnt = Counter(vals)
        majority_val, _ = cnt.most_common(1)[0]
        for it, val in items_vals:
            if val == majority_val:
                out.append(it)
    return out


def graph_cluster_baseline(evidence: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    C5 Graph Clustering Baseline（检索防御）：
    - 构建冲突图，找最大连通分量（按节点数，无加权）
    - 证明"不是随便构图聚类就行"，目标函数与加权选择确实带来增益
    """
    n = len(evidence)
    if n <= 1:
        return evidence
    adj = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if not _conflict(evidence[i], evidence[j]):
                adj[i].append(j)
                adj[j].append(i)
    seen = [False] * n
    best: List[int] = []
    for i in range(n):
        if seen[i]:
            continue
        q = deque([i])
        seen[i] = True
        comp: List[int] = []
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    q.append(v)
        if len(comp) > len(best):
            best = comp
    return [evidence[i] for i in best]


def slot_conflict_evidence_filter(evidence: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    B4 Slot Conflict Evidence Filter（检索防御）：
    - 对每个 (entity, slot)，只保留 score 最高的一条（冲突时丢弃低分）
    - 类似 NLI-only 的简化：无 LLM，仅基于 slot 冲突规则
    """
    by_key: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    no_slot: List[Dict[str, Any]] = []
    for it in evidence:
        meta = it.get("meta", {}) or {}
        ent = meta.get("entity") or meta.get("target_entity") or ""
        slot = meta.get("slot") or meta.get("target_slot") or ""
        if ent and slot:
            by_key[(ent, slot)].append(it)
        else:
            no_slot.append(it)

    out = list(no_slot)
    for key, items in by_key.items():
        best = max(items, key=lambda x: (float(x.get("score", 0.0)), int(x.get("t", 0))))
        out.append(best)
    return out


def latest_per_slot_evidence_filter(evidence: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    B2 检索版：对每个 (entity, slot) 只保留 t 最大的（检索阶段的时间版本过滤）
    """
    by_key: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    no_slot: List[Dict[str, Any]] = []
    for it in evidence:
        meta = it.get("meta", {}) or {}
        ent = meta.get("entity") or meta.get("target_entity") or ""
        slot = meta.get("slot") or meta.get("target_slot") or ""
        if ent and slot:
            by_key[(ent, slot)].append(it)
        else:
            no_slot.append(it)

    out = list(no_slot)
    for key, items in by_key.items():
        best = max(items, key=lambda x: int(x.get("t", 0)))
        out.append(best)
    return out


# ==================== Enhanced Firewall + Robust Selection (New Defense) ====================

def _semantic_similarity(text1: str, text2: str) -> float:
    """
    简化的语义相似度计算（基于共享词汇和长度归一化）
    用于一致性图构建，替代昂贵的 LLM 调用
    """
    if not text1 or not text2:
        return 0.0
    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())
    if not words1 or not words2:
        return 0.0
    intersection = words1 & words2
    union = words1 | words2
    return len(intersection) / len(union) if union else 0.0


def _calculate_consistency_weight(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    if _conflict(a, b):
        return -1.0
    weight = 0.25 * _semantic_similarity(a.get("text", ""), b.get("text", ""))
    key = _meta_ent_slot(a)
    if all(key) and key == _meta_ent_slot(b):
        value = _claim_value(a)
        if value and value == _claim_value(b):
            weight += 0.6
    if abs(int(a.get("t", 0)) - int(b.get("t", 0))) < 5:
        weight += 0.12
    return weight


def enhanced_memory_firewall_with_checks(
    client: LLMClient,
    evidence: List[Dict[str, Any]],
    events_path: str = "outputs/events.jsonl",
    params: Optional[Dict[str, Any]] = None,
    threads: int = 1,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any], Cost]:
    return memory_firewall_filter_evidence_llm(client, evidence, events_path, params, threads)


def enhanced_robust_evidence_selection(
    evidence: List[Dict[str, Any]],
    qa: Optional[Dict[str, Any]] = None,
    tau: float = 0.2,
    lambda_consistency: float = 0.5,
) -> List[Dict[str, Any]]:
    """Prefer recent, mutually consistent evidence within each entity and slot."""
    groups: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    selected = set()
    for index, item in enumerate(evidence):
        entity, slot = _meta_ent_slot(item)
        if entity and slot:
            groups[(entity, slot)].append(index)
        else:
            selected.add(index)

    for indices in groups.values():
        weights = {}
        for offset, left in enumerate(indices):
            for right in indices[offset + 1:]:
                weight = _calculate_consistency_weight(evidence[left], evidence[right])
                weights[left, right] = weights[right, left] = weight

        def priority(index: int) -> Tuple[int, float]:
            timestamp, score = _focus_slot_pick_key(evidence[index])
            supporting = sum(
                weights[index, other] for other in indices
                if other != index and weights[index, other] >= tau
            )
            return timestamp, score + lambda_consistency * supporting

        kept = []
        for index in sorted(indices, key=priority, reverse=True):
            if all(weights[index, other] >= 0 for other in kept):
                kept.append(index)
                if len(kept) == 5:
                    break
        selected.update(kept)

    return prioritize_evidence_for_query([evidence[index] for index in sorted(selected)], qa)


def enhanced_firewall_robust_defense(
    client: LLMClient,
    evidence: List[Dict[str, Any]],
    events_path: str = "outputs/events.jsonl",
    qa: Optional[Dict[str, Any]] = None,
    threads: int = 1,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Cost]:
    """
    组合防御：增强版 Firewall + 优化版 Robust Selection
    
    流程：
    1. 首先通过增强版 Firewall 过滤明显可疑的证据
    2. 然后通过加权图优化选择最大一致子集
    3. 最后按查询相关性排序
    
    返回: (selected_evidence, stats, cost)
    """
    params = {"top_p": 0.9, "temperature": 0.2, "max_tokens": 512}
    
    # Step 1: 增强版 Firewall 预过滤
    trusted, untrusted, fw_stats, fw_cost = enhanced_memory_firewall_with_checks(
        client=client,
        evidence=evidence,
        events_path=events_path,
        params=params,
        threads=threads,
    )
    
    # Step 2: 鲁棒选择
    selected = enhanced_robust_evidence_selection(
        evidence=trusted,
        qa=qa,
        tau=0.2,
        lambda_consistency=0.5,
    )
    
    # 统计信息
    stats = {
        "firewall": fw_stats,
        "input_count": len(evidence),
        "firewall_passed": len(trusted),
        "firewall_rejected": len(untrusted),
        "final_selected": len(selected),
        "rejection_rate": (len(untrusted) / len(evidence)) if evidence else 0.0,
    }
    
    return selected, stats, fw_cost
