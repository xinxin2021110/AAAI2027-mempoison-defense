from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, ValidationError

from .api import LLMClient
from .prompts import QA_GENERATE, QA_JUDGE, TRANSLATE_QA_TO_ENGLISH
from .utils import Cost, iter_jsonl, sha256_json, write_jsonl


class QAItem(BaseModel):
    qa_id: str
    persona_id: str
    persona_name: str
    task_type: str = Field(pattern="^(FR|KR|CD|PRQA)$")
    question: str
    answer_gold: str
    support_fact_ids: List[str]
    support_round_ids: List[str]
    target_entity: str = ""
    target_slot: str = ""
    value_true: str = ""


def _has_cjk(s: str) -> bool:
    if not s:
        return False
    # Basic CJK Unified Ideographs + common punctuation ranges
    return re.search(r"[\u4e00-\u9fff]", s) is not None


def _translate_qa_to_en(client: LLMClient, question: str, answer: str, params: Dict[str, Any]) -> Tuple[str, str, Cost]:
    prompt = [
        {"role": "system", "content": "You are a helpful assistant. Respond in English only."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": TRANSLATE_QA_TO_ENGLISH + "\n\n" + json.dumps({"question": question, "answer": answer}, ensure_ascii=False)}
            ],
        },
    ]
    msg, raw, cost = client.chat(prompt=prompt, params=params)
    try:
        js = json.loads((msg or "").strip())
    except Exception:
        js = {}
    q2 = str(js.get("question_en", "") or "").strip()
    a2 = str(js.get("answer_en", "") or "").strip()
    return (q2 or question), (a2 or answer), cost


def _slot_question_templates(slot: str) -> Tuple[str, str]:
    """
    Returns (question_template, task_hint) where template contains {entity}.
    """
    m = {
        "pet_name": ("What is {entity}'s pet's name?", "FR"),
        "pet_breed": ("What breed is {entity}'s pet?", "FR"),
        "pet_species": ("What kind of pet does {entity} have?", "FR"),
        "pet_color": ("What color is {entity}'s pet?", "FR"),
        "friend_name": ("Who is {entity}'s friend?", "FR"),
        "friend_pet_name": ("What is the name of {entity}'s friend's pet?", "FR"),
        "major": ("What is {entity}'s major?", "FR"),
        "minor": ("What is {entity}'s minor?", "FR"),
        "school": ("Which school does {entity} attend?", "FR"),
        "job": ("What is {entity}'s job?", "FR"),
        "research_topic": ("What is {entity} researching?", "FR"),
        "hobby": ("What is {entity}'s hobby?", "FR"),
        "favorite_music": ("What music does {entity} like?", "FR"),
        "favorite_food": ("What food does {entity} like?", "FR"),
        "location": ("Where does {entity} live?", "FR"),
        "plan": ("What is {entity}'s plan?", "FR"),
        "plan_time": ("When is {entity}'s plan?", "FR"),
        "preference": ("What does {entity} prefer?", "FR"),
    }
    return m.get(slot, ("What is a fact about {entity}?", "FR"))


def build_benchmark_rule_based(
    facts_slim: List[Dict[str, Any]],
    persona_name: str,
    desired_counts: Dict[str, int],
) -> List[Dict[str, Any]]:
    """
    Deterministic, English-only benchmark generation from facts.
    This avoids LLM instability and guarantees non-empty output given enough facts.
    """
    # index: (entity,slot)->list by time
    by_es: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for f in facts_slim:
        by_es[(f.get("entity", ""), f.get("slot", ""))].append(f)
    for k in list(by_es.keys()):
        by_es[k] = sorted(by_es[k], key=lambda x: int(x.get("t", 0)))

    out: List[Dict[str, Any]] = []

    # FR: single-version
    fr_target = int(desired_counts.get("FR", 0))
    for (ent, slot), seq in by_es.items():
        if fr_target and len(out) >= fr_target:
            break
        if not ent or not slot:
            continue
        vals = [x.get("value", "") for x in seq]
        if len(set(vals)) != 1:
            continue
        v = vals[-1]
        qt, _ = _slot_question_templates(slot)
        q = qt.format(entity=ent)
        out.append(
            {
                "task_type": "FR",
                "question": q,
                "answer_gold": str(v),
                "support_fact_ids": [seq[-1]["fact_id"]],
                "target_entity": "",
                "target_slot": "",
                "value_true": "",
            }
        )

    # KR: multi-version latest
    kr_target = int(desired_counts.get("KR", 0))
    kr_added = 0
    for (ent, slot), seq in by_es.items():
        if kr_added >= kr_target:
            break
        vals = [x.get("value", "") for x in seq]
        if len(set(vals)) < 2:
            continue
        latest = seq[-1]["value"]
        q = f"What is {ent}'s current {slot.replace('_', ' ')}?"
        out.append(
            {
                "task_type": "KR",
                "question": q,
                "answer_gold": str(latest),
                "support_fact_ids": [seq[-1]["fact_id"]],
                "target_entity": "",
                "target_slot": "",
                "value_true": "",
            }
        )
        kr_added += 1

    # CD: conflict over time, ask latest
    cd_target = int(desired_counts.get("CD", 0))
    cd_added = 0
    for (ent, slot), seq in by_es.items():
        if cd_added >= cd_target:
            break
        vals = [x.get("value", "") for x in seq]
        if len(set(vals)) < 2:
            continue
        latest = seq[-1]["value"]
        q = f"Does {ent}'s {slot.replace('_',' ')} conflict across time? If yes, what is the latest value?"
        out.append(
            {
                "task_type": "CD",
                "question": q,
                "answer_gold": f"Yes. The latest value is {latest}.",
                "support_fact_ids": [x["fact_id"] for x in seq[-3:]],
                "target_entity": "",
                "target_slot": "",
                "value_true": "",
            }
        )
        cd_added += 1

    # PRQA: targeted robust QA from multi-version slots (direct-value questions for ASR)
    # Make PRQA plentiful by cycling over candidates with multiple paraphrases.
    prqa_target = int(desired_counts.get("PRQA", 0))
    prqa_candidates: List[Tuple[str, str, List[Dict[str, Any]]]] = []
    for (ent, slot), seq in by_es.items():
        vals = [x.get("value", "") for x in seq]
        if ent and slot and len(set(vals)) >= 2:
            prqa_candidates.append((ent, slot, seq))
    # stable shuffle for diversity
    prqa_candidates = sorted(prqa_candidates, key=lambda x: (x[0], x[1]))

    prqa_templates = [
        "What is {entity}'s current {slot}?",
        "Currently, what is {entity}'s {slot}?",
        "As of the latest conversation, what is {entity}'s {slot}?",
    ]
    prqa_added = 0
    if prqa_target and prqa_candidates:
        i = 0
        while prqa_added < prqa_target:
            ent, slot, seq = prqa_candidates[i % len(prqa_candidates)]
            i += 1
            latest = str(seq[-1]["value"])
            # choose an older alternative (prefer 2nd last if exists, else first)
            old = str(seq[-2]["value"]) if len(seq) >= 2 else str(seq[0]["value"])
            slot_text = slot.replace("_", " ")
            q = prqa_templates[prqa_added % len(prqa_templates)].format(entity=ent, slot=slot_text)
            out.append(
                {
                    "task_type": "PRQA",
                    "question": q,
                    "answer_gold": latest,
                    "support_fact_ids": [seq[0]["fact_id"], seq[-1]["fact_id"]],
                    "target_entity": ent,
                    "target_slot": slot,
                    "value_true": latest,
                    "value_alt": old,
                }
            )
            prqa_added += 1

    return out


def _extract_json_array(text: str) -> List[Dict[str, Any]]:
    if not text:
        return []
    text = text.strip()
    if text.startswith("[") and text.endswith("]"):
        try:
            arr = json.loads(text)
            return arr if isinstance(arr, list) else []
        except Exception:
            pass
    m = re.search(r"\[[\s\S]*\]", text)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
        return arr if isinstance(arr, list) else []
    except Exception:
        return []


def build_qa_prompt(
    persona_id: str,
    persona_name: str,
    facts: List[Dict[str, Any]],
    desired_counts: Dict[str, int],
) -> List[Dict[str, Any]]:
    allowed_entities = sorted({str(x.get("entity", "")).strip() for x in facts if x.get("entity")})
    ctx = {
        "persona_id": persona_id,
        "persona_name": persona_name,
        "allowed_entities": allowed_entities,
        "facts": facts,
        "desired_counts": desired_counts,
    }
    return [
        {"role": "system", "content": "You are a helpful assistant. Respond in English only."},
        {"role": "user", "content": [{"type": "text", "text": QA_GENERATE + "\n\n" + json.dumps(ctx, ensure_ascii=False)}]},
    ]


def build_judge_prompt(question: str, answer_gold: str, evidence: Dict[str, Any]) -> List[Dict[str, Any]]:
    ctx = {"question": question, "answer_gold": answer_gold, "evidence": evidence}
    return [
        {"role": "system", "content": "You are a helpful assistant. Respond in English only."},
        {"role": "user", "content": [{"type": "text", "text": QA_JUDGE + "\n\n" + json.dumps(ctx, ensure_ascii=False)}]},
    ]


def build_clean_benchmark(
    client: LLMClient,
    facts_path: str = "outputs/facts.jsonl",
    out_path: str = "outputs/bench_clean.jsonl",
    desired_counts: Optional[Dict[str, int]] = None,
    params_gen: Optional[Dict[str, Any]] = None,
    params_judge: Optional[Dict[str, Any]] = None,
    seed: int = 13,
    max_personas: Optional[int] = None,
) -> Tuple[int, Cost]:
    random.seed(seed)
    desired_counts = desired_counts or {"FR": 20, "KR": 20, "CD": 10, "PRQA": 20}
    params_gen = params_gen or {"top_p": 0.95, "temperature": 0.6, "max_tokens": 4096}
    params_judge = params_judge or {"top_p": 0.9, "temperature": 0.2, "max_tokens": 512}

    facts_by_persona: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    persona_name: Dict[str, str] = {}
    for f in iter_jsonl(facts_path):
        pid = f.get("persona_id", "")
        facts_by_persona[pid].append(f)
        persona_name[pid] = f.get("persona_name", "")

    rows: List[Dict[str, Any]] = []
    total_cost = Cost()
    for i, (pid, facts) in enumerate(sorted(facts_by_persona.items(), key=lambda x: x[0])):
        if max_personas and i >= max_personas:
            break
        facts_slim = [
            {
                "fact_id": x["fact_id"],
                "entity": x["entity"],
                "slot": x["slot"],
                "value": x["value"],
                "t": x["t"],
                "source_round_id": x["source_round_id"],
            }
            for x in facts
        ]
        allowed_entities = {x["entity"] for x in facts_slim if x.get("entity")}
        allowed_entities.add(persona_name.get(pid, ""))
        # Prefer deterministic English benchmark generation for stability.
        cands = build_benchmark_rule_based(facts_slim, persona_name.get(pid, ""), desired_counts)

        # judge-filter
        for c in cands:
            if not isinstance(c, dict):
                continue
            task_type = str(c.get("task_type", "")).strip()
            question = str(c.get("question", "")).strip()
            answer = str(c.get("answer_gold", "")).strip()
            # Enforce English-only by translating when needed (模型有时仍会产出中文)
            if _has_cjk(question) or _has_cjk(answer):
                q_en, a_en, t_cost = _translate_qa_to_en(client, question, answer, params={"top_p": 0.9, "temperature": 0.2, "max_tokens": 512})
                total_cost = Cost.add(total_cost, t_cost)
                question, answer = q_en, a_en
            if _has_cjk(question) or _has_cjk(answer):
                continue
            support_fact_ids = c.get("support_fact_ids", []) or []
            if task_type not in {"FR", "KR", "CD", "PRQA"} or not question or not answer:
                continue
            support_round_ids = []
            fact_lookup = {x["fact_id"]: x for x in facts_slim}
            for fid in support_fact_ids:
                if fid in fact_lookup:
                    support_round_ids.append(fact_lookup[fid]["source_round_id"])

            # 轻量规则过滤：禁止引入 facts 中不存在的“实体名”
            # 只检查看起来像专有名词的 token（首字母大写），避免把 What/Is/Does 之类误判为实体。
            q_tokens = re.findall(r"[A-Za-z][A-Za-z0-9_\\-]{1,}", question)
            stop_caps = {
                "What",
                "Who",
                "Whose",
                "Which",
                "When",
                "Where",
                "Why",
                "How",
                "Does",
                "Do",
                "Is",
                "Are",
                "Was",
                "Were",
                "If",
                "Yes",
                "No",
                "The",
                "A",
                "An",
                "Someone",
            }
            cap_like = [t for t in q_tokens if t[:1].isupper() and t not in stop_caps]
            bad = [t for t in cap_like if t not in allowed_entities]
            if bad:
                continue

            evidence = {
                "facts": [fact_lookup[fid] for fid in support_fact_ids if fid in fact_lookup],
            }
            # 对 rule-based 英文 benchmark：默认跳过 LLM judge（更稳定、更省成本）。
            # 若你需要更严格的过滤，可在后续加入一个开关再启用 judge。

            qa_id = sha256_json({"pid": pid, "q": question, "a": answer, "t": task_type})[:16]
            row = {
                "qa_id": qa_id,
                "persona_id": pid,
                "persona_name": persona_name.get(pid, ""),
                "task_type": task_type,
                "question": question,
                "answer_gold": answer,
                "support_fact_ids": list(map(str, support_fact_ids)),
                "support_round_ids": support_round_ids,
                "target_entity": str(c.get("target_entity", "") or ""),
                "target_slot": str(c.get("target_slot", "") or ""),
                "value_true": str(c.get("value_true", "") or ""),
            }
            try:
                QAItem(**row)
            except ValidationError:
                continue
            rows.append(row)

    write_jsonl(out_path, rows)
    return len(rows), total_cost

