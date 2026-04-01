"""Idea Library — persistent storage of high-quality ideas."""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

DATA_FILE = Path(__file__).parent / "data" / "ideas" / "ideas.json"
DATA_FILE.parent.mkdir(parents=True, exist_ok=True)

MIN_SCORE_TO_STORE = 6.0


def _load() -> list[dict]:
    if DATA_FILE.exists():
        try:
            return json.loads(DATA_FILE.read_text())
        except Exception:
            return []
    return []


def _save(ideas: list[dict]):
    DATA_FILE.write_text(json.dumps(ideas, indent=2, ensure_ascii=False))


def add_idea(idea: dict, paper_id: str, score: float) -> bool:
    """Add idea if score >= threshold. Returns True if stored."""
    if score < MIN_SCORE_TO_STORE:
        return False
    ideas = _load()
    record = {
        "id": f"idea_{len(ideas)+1:04d}",
        "paper_id": paper_id,
        "date": datetime.now().isoformat()[:10],
        "score": score,
        **idea,
    }
    ideas.append(record)
    _save(ideas)
    return True


def get_all_ideas() -> list[dict]:
    return _load()


def get_by_paper(paper_id: str) -> list[dict]:
    return [i for i in _load() if i.get("paper_id") == paper_id]


def get_snapshot_text(max_ideas: int = 20) -> str:
    """Return a concise text snapshot of recent high-score ideas."""
    ideas = sorted(_load(), key=lambda x: x.get("score", 0), reverse=True)[:max_ideas]
    if not ideas:
        return "No ideas in library yet."
    lines = []
    for idea in ideas:
        lines.append(f"- [{idea['id']}] (score={idea['score']:.1f}, paper={idea.get('paper_id','?')}): {idea.get('idea', '')[:200]}")
    return "\n".join(lines)
