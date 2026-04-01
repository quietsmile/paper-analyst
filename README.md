# Paper Deep Analysis Agent

A multi-agent system for deep academic paper analysis, producing high-confidence, logically-derived research insights.

## Architecture

```
Input (PDF / arXiv URL / text)
  ↓
[paper_library] → structured paper digest
  ↓
[main_agent] orchestrates:
  ├── [6 critic agents] parallel analysis from different angles
  └── [thinking agents] extended thinking → high-confidence ideas
  ↓
Ranked insights + persistent idea library
```

## 6 Critic Agents

| Critic | Focus |
|--------|-------|
| Assumption Relaxer | Which strong assumptions can be relaxed for stronger conclusions? |
| Structural Redundancy | Which method steps are logically redundant or replaceable? |
| Scope Critic | Does the paper's proof cover more than the authors claimed? |
| Theoretical Tightness | Where is the analysis loose? Can bounds be tightened? |
| Logical Inconsistency | Where are contradictions or self-inconsistencies? |
| Combination Critic | What new results follow from combining with known theorems? |

## Usage

```bash
# arXiv paper
python run.py --arxiv https://arxiv.org/abs/2412.xxxxx

# PDF
python run.py --pdf paper.pdf

# Multiple papers
python run.py --arxiv URL1 URL2

# Raw text
python run.py --text "paper content..."
```

## Output

- Real-time terminal progress
- Final Markdown report in `data/reports/`
- Persistent idea library in `data/ideas/ideas.json`

## Design Principles

- **High-confidence only**: ideas require a complete logical chain; `confidence: "high"` ideas only
- **Extended thinking**: thinking agents use Claude's extended thinking (Opus)
- **Critics use Sonnet** (fast); **Main + Thinking use Opus** (quality)
- **Iterative**: up to 3 rounds, stops when avg top-3 score ≥ 7.0/10

## Setup

```bash
pip install anthropic pdfplumber requests

# Configure LLM endpoint in llm.py (default: localhost:8787 Runway proxy)
```
