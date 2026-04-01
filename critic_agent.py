"""6 Critic Agents — each analyzes the paper digest from a specific angle."""

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from llm import LLMClient, SONNET

CRITICS = [
    {
        "id": "assumption_relaxer",
        "name": "Assumption Relaxer",
        "description": "论文依赖哪些非必要的强假设？放松后逻辑上能推出更强的结论？",
        "prompt": """You are the Assumption Relaxer critic. Your job:
1. Identify strong assumptions the paper relies on that may not be necessary
2. For each assumption, reason: if we relax it, what stronger or more general conclusion follows?
3. Focus ONLY on conclusions reachable by pure logical reasoning — not empirical experiments
4. Select 1-2 most promising sub-problems where relaxing an assumption leads to a logically provable stronger result

Output format (JSON):
{
  "analysis": "brief analysis of key assumptions",
  "sub_problems": [
    {
      "assumption": "the specific assumption being relaxed",
      "relaxed_form": "what weaker version we'd use instead",
      "expected_conclusion": "what stronger result should logically follow",
      "reasoning": "why this should be provable without experiments"
    }
  ]
}""",
    },
    {
        "id": "structural_redundancy",
        "name": "Structural Redundancy Critic",
        "description": "方法中哪些步骤在逻辑上是多余的、或等价可替换的？",
        "prompt": """You are the Structural Redundancy Critic. Your job:
1. Identify steps/components in the methodology that are logically redundant or equivalently replaceable
2. Reason from first principles: does removing/replacing this change the theoretical guarantees?
3. Select 1-2 most promising sub-problems about structural simplifications that can be argued logically

Output format (JSON):
{
  "analysis": "brief analysis of methodology structure",
  "sub_problems": [
    {
      "component": "the specific redundant/replaceable component",
      "redundancy_argument": "why it is logically unnecessary or equivalent",
      "simplified_version": "what a cleaner version would look like",
      "logical_basis": "the logical chain supporting this simplification"
    }
  ]
}""",
    },
    {
        "id": "scope_critic",
        "name": "Scope Critic",
        "description": "论文的论证实际上覆盖了更广的场景，但作者没有意识到？",
        "prompt": """You are the Scope Critic. Your job:
1. Identify cases where the paper's formal arguments actually cover broader scenarios than the authors claimed
2. Find implicit generality the authors left on the table
3. Select 1-2 sub-problems where you can argue by logic that the results apply more broadly

Output format (JSON):
{
  "analysis": "analysis of scope and claimed vs actual coverage",
  "sub_problems": [
    {
      "claimed_scope": "what the paper claims it applies to",
      "actual_scope": "what the formal argument actually covers",
      "generalization": "the broader result that logically follows",
      "argument": "why the same proof/argument works in the broader case"
    }
  ]
}""",
    },
    {
        "id": "theoretical_tightness",
        "name": "Theoretical Tightness Critic",
        "description": "理论分析在哪里留了松弛？可以在不做实验的情况下推出更紧的界或结论？",
        "prompt": """You are the Theoretical Tightness Critic. Your job:
1. Identify where the paper's theoretical analysis is loose (slack in bounds, conservative estimates)
2. Reason: can we derive tighter bounds or stronger guarantees using existing tools/techniques?
3. Select 1-2 sub-problems where tightening is achievable through pure mathematical reasoning

Output format (JSON):
{
  "analysis": "assessment of theoretical tightness",
  "sub_problems": [
    {
      "loose_element": "where the analysis is loose",
      "slack_source": "why there is slack here",
      "tighter_approach": "how to get a tighter result",
      "techniques_needed": "what mathematical tools would be needed"
    }
  ]
}""",
    },
    {
        "id": "logical_inconsistency",
        "name": "Logical Inconsistency Critic",
        "description": "论文各部分之间有哪些逻辑矛盾或未自洽的地方？",
        "prompt": """You are the Logical Inconsistency Critic. Your job:
1. Identify logical contradictions or inconsistencies between different parts of the paper
2. Find places where stated assumptions contradict conclusions, or where two claims cannot both be true
3. Select 1-2 most significant inconsistencies that reveal a deeper logical issue worth exploring

Output format (JSON):
{
  "analysis": "overall consistency assessment",
  "sub_problems": [
    {
      "claim_a": "first claim or component",
      "claim_b": "second claim or component that conflicts",
      "inconsistency": "how they contradict each other logically",
      "resolution": "what a logically consistent version would look like"
    }
  ]
}""",
    },
    {
        "id": "combination_critic",
        "name": "Combination Critic",
        "description": "存在哪些已知成立的结论，与本文组合后能在逻辑上直接推出新结论？",
        "prompt": """You are the Combination Critic. Your job:
1. Identify well-known results from the broader literature that, when combined with this paper's results, logically yield new conclusions
2. Think about: what does this paper's result + [known theorem X] imply?
3. Select 1-2 combinations where the new conclusion follows by pure logical deduction

Output format (JSON):
{
  "analysis": "identification of combinable external results",
  "sub_problems": [
    {
      "paper_result": "the specific result from this paper",
      "known_result": "the external known result being combined",
      "source": "where this known result comes from",
      "combined_conclusion": "what new result logically follows from combining them",
      "deduction_chain": "the step-by-step logical deduction"
    }
  ]
}""",
    },
]


def run_critic(critic: dict, digest: dict, idea_snapshot: str, llm: LLMClient) -> dict:
    """Run a single critic agent. Returns {critic_id, name, sub_problems, raw}."""
    digest_text = json.dumps(digest, indent=2, ensure_ascii=False)

    system = critic["prompt"]

    idea_context = ""
    if idea_snapshot and idea_snapshot != "No ideas in library yet.":
        idea_context = f"\n\nExisting ideas (avoid duplicating these):\n{idea_snapshot}"

    user_msg = f"""Paper digest:
{digest_text}
{idea_context}

Analyze from your specific angle and output the JSON as specified."""

    resp = llm.chat(
        [{"role": "user", "content": user_msg}],
        system=system,
        max_tokens=2000,
    )

    # Parse JSON
    sub_problems = []
    raw = resp
    try:
        json_match = re.search(r'\{.*\}', resp, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group())
            sub_problems = data.get("sub_problems", [])
    except Exception as e:
        print(f"  [critic:{critic['id']}] Warning: could not parse JSON: {e}")

    return {
        "critic_id": critic["id"],
        "name": critic["name"],
        "sub_problems": sub_problems,
        "raw": raw,
    }


def run_all_critics(
    digest: dict,
    idea_snapshot: str,
    max_workers: int = 6,
) -> list[dict]:
    """Run all 6 critics in parallel. Returns list of critic results."""
    llm = LLMClient(model=SONNET)
    results = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(run_critic, critic, digest, idea_snapshot, llm): critic
            for critic in CRITICS
        }
        for future in as_completed(futures):
            critic = futures[future]
            try:
                result = future.result()
                n = len(result.get("sub_problems", []))
                print(f"  [critic:{result['name']}] Done — {n} sub-problem(s) identified")
                results.append(result)
            except Exception as e:
                print(f"  [critic:{critic['name']}] ERROR: {e}")
                results.append({
                    "critic_id": critic["id"],
                    "name": critic["name"],
                    "sub_problems": [],
                    "error": str(e),
                })

    return results
