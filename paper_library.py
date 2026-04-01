"""Paper Library — ingestion and storage of paper digests."""

import json
import hashlib
import re
from pathlib import Path
from typing import Optional

import requests

from llm import LLMClient, OPUS

DATA_DIR = Path(__file__).parent / "data" / "papers"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _paper_id(source: str) -> str:
    return hashlib.md5(source.encode()).hexdigest()[:12]


def _fetch_arxiv_text(url: str) -> tuple[str, str]:
    """Fetch paper text from arXiv. Returns (title, text)."""
    # Convert abs URL to html URL for better text extraction
    arxiv_id = re.search(r"arxiv\.org/(?:abs|pdf)/([0-9v.]+)", url)
    if not arxiv_id:
        raise ValueError(f"Cannot parse arXiv ID from: {url}")
    aid = arxiv_id.group(1)

    # Try HTML version first (better structure)
    html_url = f"https://arxiv.org/html/{aid}"
    abs_url = f"https://arxiv.org/abs/{aid}"

    title = ""
    text = ""

    try:
        resp = requests.get(abs_url, timeout=30)
        resp.raise_for_status()
        html = resp.text
        # Extract title
        m = re.search(r'<h1[^>]*class="title[^"]*"[^>]*>(.*?)</h1>', html, re.DOTALL)
        if m:
            title = re.sub(r'<[^>]+>', '', m.group(1)).strip()
            title = title.replace("Title:", "").strip()
        # Extract abstract
        m = re.search(r'<blockquote[^>]*class="abstract[^"]*"[^>]*>(.*?)</blockquote>', html, re.DOTALL)
        if m:
            abstract = re.sub(r'<[^>]+>', '', m.group(1)).strip()
            abstract = abstract.replace("Abstract:", "").strip()
            text = f"Abstract:\n{abstract}\n\n"
    except Exception as e:
        print(f"  Warning: Could not fetch abstract page: {e}")

    # Try HTML full text
    try:
        resp = requests.get(html_url, timeout=60)
        if resp.status_code == 200:
            html = resp.text
            # Remove script/style tags
            html = re.sub(r'<script[^>]*>.*?</script>', '', html, flags=re.DOTALL)
            html = re.sub(r'<style[^>]*>.*?</style>', '', html, flags=re.DOTALL)
            # Strip remaining tags
            plain = re.sub(r'<[^>]+>', ' ', html)
            plain = re.sub(r'\s+', ' ', plain).strip()
            text += plain[:80000]  # limit
    except Exception as e:
        print(f"  Warning: HTML full text failed: {e}, using abstract only")

    if not text:
        raise ValueError(f"Could not fetch any content from {url}")
    if not title:
        title = f"arXiv:{aid}"
    return title, text


def _read_pdf(path: str) -> tuple[str, str]:
    """Read PDF and return (title, text)."""
    import pdfplumber
    text_parts = []
    title = Path(path).stem
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages):
            t = page.extract_text()
            if t:
                text_parts.append(t)
            if i == 0 and t:
                # Try to get title from first page
                lines = [l.strip() for l in t.split('\n') if l.strip()]
                if lines:
                    title = lines[0][:200]
    return title, "\n".join(text_parts)[:80000]


def _generate_digest(raw_title: str, raw_text: str, llm: LLMClient) -> dict:
    """Use LLM to generate structured digest from raw paper text."""
    system = """You are a research paper analyst. Extract a structured digest from the given paper text.
Output a valid JSON object with these exact fields:
{
  "title": "paper title",
  "problem": "what problem does this paper solve (2-3 sentences)",
  "contributions": ["contribution 1", "contribution 2", ...],
  "methodology": "key technical approach (3-5 sentences)",
  "key_assumptions": ["assumption 1", "assumption 2", ...],
  "theoretical_results": "main theoretical results or bounds if any",
  "experiments": "what was tested and main findings (2-3 sentences)",
  "results": "key quantitative results",
  "limitations": "acknowledged or apparent limitations",
  "connections": "how this relates to other known work"
}
Be concise and precise. No raw text, only structured information."""

    prompt = f"Paper title: {raw_title}\n\nPaper content (may be partial):\n{raw_text[:60000]}"
    resp = llm.chat(
        [{"role": "user", "content": prompt}],
        system=system,
        max_tokens=3000,
    )
    # Extract JSON
    json_match = re.search(r'\{.*\}', resp, re.DOTALL)
    if json_match:
        return json.loads(json_match.group())
    raise ValueError(f"Could not parse digest JSON from LLM response: {resp[:500]}")


def ingest_paper(source: str, source_type: str = "auto", llm: Optional[LLMClient] = None) -> dict:
    """
    Ingest a paper from URL/PDF/text.
    source_type: "arxiv", "pdf", "text", or "auto"
    Returns the paper digest dict (and saves to disk).
    """
    pid = _paper_id(source)
    cache_path = DATA_DIR / f"{pid}.json"
    if cache_path.exists():
        print(f"  [paper_library] Using cached digest: {pid}")
        return json.loads(cache_path.read_text())

    if llm is None:
        llm = LLMClient(model=OPUS)

    print(f"  [paper_library] Ingesting paper (id={pid})...")

    if source_type == "auto":
        if "arxiv.org" in source:
            source_type = "arxiv"
        elif source.endswith(".pdf"):
            source_type = "pdf"
        else:
            source_type = "text"

    if source_type == "arxiv":
        title, raw_text = _fetch_arxiv_text(source)
    elif source_type == "pdf":
        title, raw_text = _read_pdf(source)
    else:
        title = "User-provided text"
        raw_text = source

    print(f"  [paper_library] Generating structured digest for: {title[:80]}")
    digest = _generate_digest(title, raw_text, llm)
    digest["paper_id"] = pid
    digest["source"] = source

    cache_path.write_text(json.dumps(digest, indent=2, ensure_ascii=False))
    print(f"  [paper_library] Saved digest to {cache_path}")
    return digest


def load_paper(paper_id: str) -> Optional[dict]:
    p = DATA_DIR / f"{paper_id}.json"
    if p.exists():
        return json.loads(p.read_text())
    return None


def list_papers() -> list[dict]:
    papers = []
    for f in DATA_DIR.glob("*.json"):
        try:
            papers.append(json.loads(f.read_text()))
        except Exception:
            pass
    return papers
