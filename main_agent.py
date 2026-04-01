"""Main Agent — orchestrates the full pipeline."""

import json
import re
from pathlib import Path
from typing import Optional

from llm import LLMClient, OPUS
from paper_library import ingest_paper
from idea_library import add_idea, get_snapshot_text
from critic_agent import run_all_critics
from thinking_agent import run_all_thinking_agents

MAX_ROUNDS = 3
QUALITY_THRESHOLD = 7.0
OUTPUT_DIR = Path(__file__).parent / "data" / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _score_ideas(ideas: list[dict], llm: LLMClient) -> list[dict]:
    """Score each idea on originality, logical tightness, impact."""
    if not ideas:
        return []

    scored = []
    for idea in ideas:
        system = """You are a research quality evaluator. Score the given research idea on three dimensions.
Output JSON only:
{
  "originality": <1-10>,
  "logical_tightness": <1-10>,
  "impact": <1-10>,
  "composite": <average of three>,
  "justification": "one sentence"
}
Be strict. 10 = exceptional. 7+ = genuinely novel and rigorous. Below 6 = weak."""

        prompt = f"""Research idea to score:
{json.dumps(idea, indent=2, ensure_ascii=False)[:3000]}

Score all three dimensions."""

        try:
            resp = llm.chat([{"role": "user", "content": prompt}], system=system, max_tokens=500)
            m = re.search(r'\{.*\}', resp, re.DOTALL)
            if m:
                scores = json.loads(m.group())
                idea["scores"] = scores
                idea["composite_score"] = scores.get("composite", 0)
            else:
                idea["composite_score"] = 0
        except Exception as e:
            print(f"  [main] Scoring error: {e}")
            idea["composite_score"] = 0

        scored.append(idea)

    return sorted(scored, key=lambda x: x.get("composite_score", 0), reverse=True)


def _deduplicate(ideas: list[dict]) -> list[dict]:
    """Remove near-duplicate ideas based on idea text similarity."""
    seen = []
    deduped = []
    for idea in ideas:
        idea_text = idea.get("idea", "").lower()
        is_dup = False
        for s in seen:
            # Simple overlap check
            words_a = set(idea_text.split())
            words_b = set(s.lower().split())
            if len(words_a) > 0 and len(words_a & words_b) / len(words_a) > 0.6:
                is_dup = True
                break
        if not is_dup:
            seen.append(idea_text)
            deduped.append(idea)
    return deduped


def _generate_report(ideas: list[dict], digest: dict, paper_id: str) -> str:
    """Generate final Markdown report."""
    title = digest.get("title", "Unknown Paper")
    lines = [
        f"# Paper Analysis: {title}",
        "",
        f"**Paper ID**: {paper_id}",
        f"**Problem**: {digest.get('problem', '?')}",
        "",
        "---",
        "",
        "## High-Confidence Insights",
        "",
    ]

    stars = {10: "★★★★★", 9: "★★★★★", 8: "★★★★☆", 7: "★★★★☆", 6: "★★★☆☆", 5: "★★★☆☆"}

    for i, idea in enumerate(ideas[:5], 1):
        score = idea.get("composite_score", 0)
        scores = idea.get("scores", {})
        star = stars.get(int(score), "★★★☆☆")
        orig = scores.get("originality", "?")
        tight = scores.get("logical_tightness", "?")
        impact = scores.get("impact", "?")

        # Generate a title for the idea
        idea_text = idea.get("idea", "Untitled Insight")
        title_words = idea_text[:60] + ("..." if len(idea_text) > 60 else "")

        lines += [
            f"### {i}. {title_words} {star}",
            f"**Originality**: {orig}/10 | **Logical Tightness**: {tight}/10 | **Impact**: {impact}/10",
            f"**Source**: {idea.get('critic_source', '?')}",
            "",
            f"**核心洞察**: {idea_text}",
            "",
        ]

        chain = idea.get("logical_chain", [])
        if chain:
            lines.append("**推理链**:")
            for step in chain:
                lines.append(f"{step}")
            lines.append("")

        if idea.get("why_likely_correct"):
            lines += [f"**为什么大概率正确**: {idea['why_likely_correct']}", ""]

        if idea.get("what_could_falsify"):
            lines += [f"**如何被推翻**: {idea['what_could_falsify']}", ""]

        if idea.get("originality"):
            lines += [f"**原创性**: {idea['originality']}", ""]

        if idea.get("experiment_design"):
            lines += [f"**实验设计（如需验证）**: {idea['experiment_design']}", ""]

        if scores.get("justification"):
            lines += [f"*评分依据: {scores['justification']}*", ""]

        lines.append("---")
        lines.append("")

    return "\n".join(lines)


def run_pipeline(sources: list[str]) -> str:
    """
    Main pipeline. sources = list of (arxiv URL / PDF path / text).
    Returns path to final report.
    """
    llm = LLMClient(model=OPUS)

    # Step 1: Ingest papers
    print("\n[main_agent] Phase 0: Ingesting papers...")
    digests = []
    for src in sources:
        digest = ingest_paper(src, llm=llm)
        digests.append(digest)
        print(f"  Ingested: {digest.get('title', '?')[:80]}")

    # For simplicity, handle first paper primarily (multi-paper synthesis is future work)
    # TODO: merge digests for multi-paper analysis
    primary_digest = digests[0]
    paper_id = primary_digest["paper_id"]

    all_ideas = []
    round_num = 0

    while round_num < MAX_ROUNDS:
        round_num += 1
        print(f"\n[main_agent] === Round {round_num}/{MAX_ROUNDS} ===")

        # Step 2: Get idea library snapshot
        idea_snapshot = get_snapshot_text()

        # Step 3: Run critics in parallel
        print("\n[main_agent] Phase 1: Running 6 critic agents in parallel...")
        critic_results = run_all_critics(primary_digest, idea_snapshot)

        # Step 4: Run thinking agents in parallel
        print("\n[main_agent] Phase 2: Running thinking agents (extended thinking)...")
        new_ideas = run_all_thinking_agents(critic_results, primary_digest, idea_snapshot)
        print(f"  [main_agent] Got {len(new_ideas)} high-confidence ideas from thinking agents")

        all_ideas.extend(new_ideas)

        # Step 5: Deduplicate + score
        print("\n[main_agent] Phase 3: Deduplicating and scoring ideas...")
        all_ideas = _deduplicate(all_ideas)
        all_ideas = _score_ideas(all_ideas, llm)

        if not all_ideas:
            print("  [main_agent] No scoreable ideas yet, continuing to next round...")
            continue

        top_avg = sum(i.get("composite_score", 0) for i in all_ideas[:3]) / min(3, len(all_ideas))
        print(f"  [main_agent] Top-3 avg score: {top_avg:.1f} (threshold: {QUALITY_THRESHOLD})")

        if top_avg >= QUALITY_THRESHOLD:
            print(f"  [main_agent] Quality threshold met! Stopping iteration.")
            break
        else:
            if round_num < MAX_ROUNDS:
                print(f"  [main_agent] Below threshold, running another round with deeper focus...")

    # Step 6: Store to idea library
    print("\n[main_agent] Phase 4: Storing high-score ideas to library...")
    stored = 0
    for idea in all_ideas:
        score = idea.get("composite_score", 0)
        if add_idea(idea, paper_id, score):
            stored += 1
    print(f"  [main_agent] Stored {stored} ideas to library")

    # Step 7: Generate report
    print("\n[main_agent] Phase 5: Generating final report...")
    report = _generate_report(all_ideas, primary_digest, paper_id)

    report_path = OUTPUT_DIR / f"{paper_id}_report.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"  [main_agent] Report saved to: {report_path}")

    return str(report_path), report
