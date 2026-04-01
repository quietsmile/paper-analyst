#!/usr/bin/env python3
"""Real-time progress visualizer for Paper Analyst pipeline."""

import sys
import re
import time
from pathlib import Path
from collections import defaultdict

CRITICS = [
    ("assumption_relaxer",    "Assumption Relaxer      "),
    ("structural_redundancy", "Structural Redundancy   "),
    ("scope_critic",          "Scope Critic            "),
    ("theoretical_tightness", "Theoretical Tightness   "),
    ("logical_inconsistency", "Logical Inconsistency   "),
    ("combination_critic",    "Combination Critic      "),
]

PHASES = [
    "Phase 0: Ingesting",
    "Phase 1: Critics",
    "Phase 2: Thinking",
    "Phase 3: Scoring",
    "Phase 4: Storing",
    "Phase 5: Report",
]

STATUS = {"pending": "⬜", "running": "🔄", "done": "✅", "error": "❌"}

def parse_log(log_text: str) -> dict:
    state = {
        "phase": 0,
        "round": 0,
        "critics": {},
        "thinking": {},
        "scores": [],
        "top_score": 0.0,
        "ideas_count": 0,
        "stored": 0,
        "done": False,
        "paper_title": "",
        "errors": [],
    }

    for line in log_text.splitlines():
        # Paper ingestion
        if "Ingested:" in line:
            m = re.search(r"Ingested: (.+)", line)
            if m:
                state["paper_title"] = m.group(1).strip()
            state["phase"] = max(state["phase"], 1)

        if "Generating structured digest" in line:
            state["phase"] = max(state["phase"], 1)

        # Phase tracking
        if "Phase 1: Running 6 critic" in line:
            state["phase"] = max(state["phase"], 1)
        if "Phase 2: Running thinking" in line:
            state["phase"] = max(state["phase"], 2)
        if "Phase 3: Deduplicating" in line:
            state["phase"] = max(state["phase"], 3)
        if "Phase 4: Storing" in line:
            state["phase"] = max(state["phase"], 4)
        if "Phase 5: Generating" in line:
            state["phase"] = max(state["phase"], 5)

        # Round tracking
        m = re.search(r"Round (\d+)/(\d+)", line)
        if m:
            state["round"] = int(m.group(1))

        # Critic results
        m = re.search(r"\[critic:(.+?)\] Done — (\d+) sub-problem", line)
        if m:
            state["critics"][m.group(1)] = {"status": "done", "sub_problems": int(m.group(2))}

        m = re.search(r"\[critic:(.+?)\] ERROR", line)
        if m:
            state["critics"][m.group(1)] = {"status": "error"}

        # Thinking agents
        m = re.search(r"\[thinking:(.+?)\] Starting", line)
        if m:
            state["thinking"][m.group(1)] = {"status": "running"}

        m = re.search(r"\[thinking:(.+?)\] Done — confidence=(\w+)", line)
        if m:
            state["thinking"][m.group(1)] = {"status": "done", "confidence": m.group(2)}

        m = re.search(r"\[thinking:(.+?)\] Discarding", line)
        if m:
            cname = m.group(1)
            if cname in state["thinking"]:
                state["thinking"][cname]["status"] = "discarded"

        # Ideas count
        m = re.search(r"Got (\d+) high-confidence ideas", line)
        if m:
            state["ideas_count"] = int(m.group(1))

        # Score
        m = re.search(r"Top-3 avg score: ([\d.]+)", line)
        if m:
            state["top_score"] = float(m.group(1))

        # Stored
        m = re.search(r"Stored (\d+) ideas", line)
        if m:
            state["stored"] = int(m.group(1))

        # Done
        if "Report saved to:" in line:
            state["done"] = True

        # Errors
        if "[WARNING]" in line and "Retrying" in line:
            state["errors"].append(line.strip()[-80:])

    return state


def render(state: dict, raw_lines: int):
    lines = []
    lines.append("╔══════════════════════════════════════════════════════════════╗")
    lines.append("║         Paper Deep Analysis Agent — Live Progress            ║")
    lines.append("╚══════════════════════════════════════════════════════════════╝")
    lines.append("")

    if state["paper_title"]:
        title = state["paper_title"][:58]
        lines.append(f"  📄 Paper: {title}")
    lines.append(f"  🔁 Round: {state['round']}/3")
    lines.append("")

    # Pipeline phases
    lines.append("  ── Pipeline Phases ─────────────────────────────────────────")
    phase_names = [
        "Ingest & Digest",
        "6 Critic Agents (parallel)",
        "Thinking Agents (extended)",
        "Deduplicate & Score",
        "Store to Idea Library",
        "Generate Report",
    ]
    for i, name in enumerate(phase_names):
        if i < state["phase"]:
            icon = "✅"
        elif i == state["phase"]:
            icon = "🔄"
        else:
            icon = "⬜"
        lines.append(f"    {icon} Phase {i}: {name}")
    lines.append("")

    # Critic agents
    lines.append("  ── Critic Agents ───────────────────────────────────────────")
    critic_display = [
        ("Assumption Relaxer",     "assumption_relaxer"),
        ("Structural Redundancy",  "structural_redundancy"),
        ("Scope Critic",           "scope_critic"),
        ("Theoretical Tightness",  "theoretical_tightness"),
        ("Logical Inconsistency",  "logical_inconsistency"),
        ("Combination Critic",     "combination_critic"),
    ]
    for name, cid in critic_display:
        info = state["critics"].get(name, state["critics"].get(cid, {}))
        if not info:
            icon = "⬜"
            detail = ""
        elif info.get("status") == "done":
            icon = "✅"
            n = info.get("sub_problems", 0)
            detail = f"→ {n} sub-problem(s)"
        elif info.get("status") == "error":
            icon = "❌"
            detail = "error"
        else:
            icon = "⬜"
            detail = ""
        lines.append(f"    {icon} {name:<28} {detail}")
    lines.append("")

    # Thinking agents summary
    if state["thinking"]:
        lines.append("  ── Thinking Agents ─────────────────────────────────────────")
        done = sum(1 for v in state["thinking"].values() if v.get("status") == "done")
        disc = sum(1 for v in state["thinking"].values() if v.get("status") == "discarded")
        run  = sum(1 for v in state["thinking"].values() if v.get("status") == "running")
        total = len(state["thinking"])
        lines.append(f"    🧠 Total: {total}  ✅ High-conf: {done}  🔄 Running: {run}  🗑️  Discarded: {disc}")
        lines.append(f"    💡 High-confidence ideas collected: {state['ideas_count']}")
        lines.append("")

    # Scores
    if state["top_score"] > 0:
        bar_len = int(state["top_score"] / 10 * 20)
        bar = "█" * bar_len + "░" * (20 - bar_len)
        lines.append(f"  ── Scoring ─────────────────────────────────────────────────")
        lines.append(f"    Top-3 avg: {state['top_score']:.1f}/10  [{bar}]  (threshold: 7.0)")
        lines.append("")

    # Result
    if state["done"]:
        lines.append("  🎉 COMPLETE — Report generated!")
        if state["stored"] > 0:
            lines.append(f"  💾 {state['stored']} ideas stored to idea library")
    elif state["errors"]:
        lines.append(f"  ⚠️  Retrying... (proxy may be busy)")

    lines.append("")
    lines.append(f"  [log lines: {raw_lines}]")
    return "\n".join(lines)


def main():
    log_file = sys.argv[1] if len(sys.argv) > 1 else None
    if not log_file:
        print("Usage: watch_progress.py <log_file>")
        sys.exit(1)

    print(f"Watching: {log_file}")
    last_size = 0
    while True:
        try:
            content = Path(log_file).read_text(errors="replace")
            lines = content.splitlines()
            state = parse_log(content)

            # Clear screen
            print("\033[2J\033[H", end="")
            print(render(state, len(lines)))

            if state["done"]:
                break
        except FileNotFoundError:
            print(f"Waiting for log file: {log_file}")
        time.sleep(2)


if __name__ == "__main__":
    main()
