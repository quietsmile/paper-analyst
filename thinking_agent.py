"""Thinking Agent — uses extended thinking to generate high-confidence ideas."""

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from llm import LLMClient, OPUS

SYSTEM_PROMPT = """You are a deep reasoning agent specializing in generating high-confidence, logically-derived research insights.

Your task: given a specific research sub-problem, produce ONE insight that:
1. Can be established with HIGH CONFIDENCE through pure logical reasoning
2. Has a complete, step-by-step logical chain with no gaps
3. Is genuinely novel (not already in the idea library)

CRITICAL CONSTRAINTS:
- If you find during your reasoning that "this actually needs experiments to verify", downgrade confidence to "medium" or discard it
- Every step in logical_chain must be either (a) a known fact/theorem, or (b) directly derivable from previous steps
- what_could_falsify must be non-empty — knowing how an idea could be wrong increases its credibility
- confidence must be "high" only if you are genuinely confident the logical chain is complete and valid

Output format (JSON only, no other text):
{
  "idea": "one-sentence description of the insight",
  "logical_chain": [
    "Step 1: [premise] — known because ...",
    "Step 2: [deduction] — follows from Step 1 because ...",
    "Step 3: [conclusion] — therefore ..."
  ],
  "confidence": "high|medium|low",
  "why_likely_correct": "concise explanation of why this is almost certainly true given the logic",
  "what_could_falsify": "what logical condition or known fact, if true, would invalidate this conclusion",
  "originality": "what makes this novel compared to existing work",
  "experiment_design": "if one wanted to empirically confirm this (even though logic suffices), what would you test"
}"""


def run_thinking_agent(
    sub_problem: dict,
    critic_name: str,
    digest_summary: str,
    idea_snapshot: str,
    llm: Optional[LLMClient] = None,
) -> Optional[dict]:
    """Run thinking agent on a single sub-problem. Returns idea dict or None."""
    if llm is None:
        llm = LLMClient(model=OPUS)

    # Build clean, focused input
    problem_text = json.dumps(sub_problem, indent=2, ensure_ascii=False)

    idea_context = ""
    if idea_snapshot and idea_snapshot != "No ideas in library yet.":
        idea_context = f"\nExisting ideas to avoid duplicating:\n{idea_snapshot}\n"

    user_msg = f"""Sub-problem from {critic_name}:
{problem_text}

Paper context (brief):
{digest_summary}
{idea_context}
Generate ONE high-confidence insight. Output JSON only."""

    print(f"    [thinking:{critic_name}] Starting extended thinking...")
    try:
        thinking, response = llm.think(
            [{"role": "user", "content": user_msg}],
            system=SYSTEM_PROMPT,
            max_tokens=8000,
            thinking_budget=6000,
        )

        # Parse JSON from response
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if not json_match:
            print(f"    [thinking:{critic_name}] No JSON in response")
            return None

        idea = json.loads(json_match.group())
        confidence = idea.get("confidence", "low")
        print(f"    [thinking:{critic_name}] Done — confidence={confidence}")

        # Only return high-confidence ideas
        if confidence != "high":
            print(f"    [thinking:{critic_name}] Discarding (confidence={confidence})")
            return None

        idea["critic_source"] = critic_name
        return idea

    except Exception as e:
        print(f"    [thinking:{critic_name}] ERROR: {e}")
        return None


def _make_digest_summary(digest: dict) -> str:
    """Create a brief summary for context."""
    return f"""Title: {digest.get('title', '?')}
Problem: {digest.get('problem', '?')}
Key contributions: {', '.join(digest.get('contributions', [])[:3])}
Key assumptions: {', '.join(digest.get('key_assumptions', [])[:3])}
Theoretical results: {digest.get('theoretical_results', 'none stated')}"""


def run_all_thinking_agents(
    critic_results: list[dict],
    digest: dict,
    idea_snapshot: str,
    max_workers: int = 6,
) -> list[dict]:
    """Run thinking agents for all sub-problems in parallel. Returns list of ideas."""
    digest_summary = _make_digest_summary(digest)
    llm = LLMClient(model=OPUS)

    tasks = []
    for cresult in critic_results:
        for sp in cresult.get("sub_problems", []):
            tasks.append((sp, cresult["name"]))

    if not tasks:
        print("  [thinking] No sub-problems to process")
        return []

    print(f"  [thinking] Processing {len(tasks)} sub-problems in parallel...")
    ideas = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(run_thinking_agent, sp, name, digest_summary, idea_snapshot, llm): (sp, name)
            for sp, name in tasks
        }
        for future in as_completed(futures):
            sp, name = futures[future]
            try:
                idea = future.result()
                if idea:
                    ideas.append(idea)
            except Exception as e:
                print(f"    [thinking:{name}] Unhandled error: {e}")

    return ideas
