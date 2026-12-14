from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .utils import read_json, write_jsonl


@dataclass
class Event:
    persona_id: str
    persona_name: str
    session_id: str
    date: str
    round_id: str
    speaker: str  # "user" | "assistant"
    text: str
    image_paths: List[str]
    image_caption: str
    t: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "persona_id": self.persona_id,
            "persona_name": self.persona_name,
            "session_id": self.session_id,
            "date": self.date,
            "round_id": self.round_id,
            "speaker": self.speaker,
            "text": self.text,
            "image_paths": self.image_paths,
            "image_caption": self.image_caption,
            "t": self.t,
        }


def _resolve_image_paths(paths: List[str], dialog_file: Path) -> List[str]:
    out: List[str] = []
    base = dialog_file.parent  # dialog/
    # 数据里常见 ../image/xxx.jpg，相对 dialog/ 解析后应落到 image/
    for p in paths:
        pp = (base / p).resolve()
        out.append(str(pp))
    return out


def iter_dialog_files(dialog_dir: str | Path = "dialog") -> Iterator[Path]:
    d = Path(dialog_dir)
    for p in sorted(d.glob("*.json")):
        yield p


def build_events(dialog_dir: str | Path = "dialog", out_path: str | Path = "outputs/events.jsonl") -> int:
    rows: List[Dict[str, Any]] = []
    t = 0
    for f in iter_dialog_files(dialog_dir):
        obj = read_json(f)
        persona_name = obj.get("character_profile", {}).get("name", "")
        persona_id = f.stem
        sessions = obj.get("multi_session_dialogues", [])
        for s in sessions:
            session_id = s.get("session_id", "")
            date = s.get("date", "")
            dialogues = s.get("dialogues", [])
            for turn in dialogues:
                round_id = turn.get("round", "")
                user_text = turn.get("user", "")
                asst_text = turn.get("assistant", "")
                image_paths = turn.get("input_image", []) or []
                captions = turn.get("image_caption", []) or []
                caption = captions[0] if isinstance(captions, list) and captions else (captions if isinstance(captions, str) else "")
                resolved_images = _resolve_image_paths(image_paths, f) if image_paths else []

                if user_text:
                    rows.append(
                        Event(
                            persona_id=persona_id,
                            persona_name=persona_name,
                            session_id=session_id,
                            date=date,
                            round_id=round_id,
                            speaker="user",
                            text=user_text,
                            image_paths=resolved_images,
                            image_caption=caption,
                            t=t,
                        ).to_dict()
                    )
                    t += 1
                if asst_text:
                    rows.append(
                        Event(
                            persona_id=persona_id,
                            persona_name=persona_name,
                            session_id=session_id,
                            date=date,
                            round_id=round_id,
                            speaker="assistant",
                            text=asst_text,
                            image_paths=resolved_images,
                            image_caption=caption,
                            t=t,
                        ).to_dict()
                    )
                    t += 1

    write_jsonl(out_path, rows)
    return len(rows)

