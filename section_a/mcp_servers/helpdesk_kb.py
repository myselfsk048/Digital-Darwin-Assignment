"""MCP server `helpdesk_kb`: keyword search (BM25) over help articles KB-001.md ... in DOCS_DIR.
English and Hinglish articles are searched together; Devanagari text also works."""
import math
import os
import re
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from .common import maybe_fail

mcp = MCPServer("helpdesk_kb")
TOKEN = re.compile(r"[a-z0-9\u0900-\u097f]+")
ARTICLE_ID = re.compile(r"^KB-\d{3,6}$")
STOPWORDS = set("""a an the is are was were be to of in on for and or my me i it this that with at by from as do does did
not no can you your we our please hai hain ka ke ki ko se me mein mera meri mere mujhe aur kya nahi nhi ho hua hui
liye par pe kar karo karna kaise kab kyun to toh bhi ye yeh woh wo
how when what where which who whom why will would should could there about get got have has had if so but am been
been being their them they he she his her its us just also any some very much more most than then these those saathi mart saathimart""".split())


def _tokens(text: str) -> list[str]:
    out = []
    for t in TOKEN.findall(text.lower()):
        if t in STOPWORDS:
            continue
        out.append(t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t)  # crude plural fix
    return out


def _load_articles() -> dict[str, dict]:
    folder = Path(os.environ.get("DOCS_DIR", "data/docs"))
    articles = {}
    for path in sorted(folder.glob("KB-*.md")):
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        title = next((l[2:].strip() for l in lines if l.startswith("# ")), path.stem)
        meta = {}
        for l in lines:
            m = re.match(r"^(Category|Language|Keywords):\s*(.+)$", l)
            if m:
                meta[m.group(1).lower()] = m.group(2).strip()
        weighted = _tokens(text) + _tokens(title) * 3 + _tokens(meta.get("keywords", "")) * 3
        articles[path.stem] = {"article_id": path.stem, "title": title, "category": meta.get("category", ""),
                               "language": meta.get("language", ""), "content": text, "tokens": weighted}
    return articles


ARTICLES = _load_articles()
DOC_FREQ: dict[str, int] = {}
for _a in ARTICLES.values():
    for _t in set(_a["tokens"]):
        DOC_FREQ[_t] = DOC_FREQ.get(_t, 0) + 1
AVG_LEN = (sum(len(a["tokens"]) for a in ARTICLES.values()) / len(ARTICLES)) if ARTICLES else 1


def _bm25(query_tokens: list[str], article: dict) -> tuple[float, list[str]]:
    score, matched = 0.0, []
    n = len(ARTICLES)
    for term in set(query_tokens):
        tf = article["tokens"].count(term)
        if not tf:
            continue
        idf = math.log(1 + (n - DOC_FREQ[term] + 0.5) / (DOC_FREQ[term] + 0.5))
        score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len(article["tokens"]) / AVG_LEN))
        matched.append(term)
    return round(score, 3), sorted(matched)


@mcp.tool()
def kb_search(query: str, top_k: int = 3) -> dict:
    """Search help articles by keywords (English or Hinglish). Returns the best matches with a score, the
    matched words and a short snippet. An empty `results` list means nothing in the library matches."""
    maybe_fail("kb_search")
    q = _tokens(query)
    scored = []
    for article in ARTICLES.values():
        score, matched = _bm25(q, article)
        if score > 0:
            body = " ".join(l.strip() for l in article["content"].splitlines()
                            if l.strip() and not l.startswith(("#", "Category:", "Language:", "Keywords:")))
            scored.append({"article_id": article["article_id"], "title": article["title"],
                           "category": article["category"], "language": article["language"], "score": score,
                           "matched_terms": matched, "snippet": body[:220]})
    scored.sort(key=lambda r: -r["score"])
    return {"query": query, "results": scored[: max(1, min(int(top_k), 8))]}


@mcp.tool()
def kb_get_article(article_id: str) -> dict:
    """Return the full text of one help article, e.g. article_id='KB-007'."""
    maybe_fail("kb_get_article")
    if not ARTICLE_ID.match(article_id or ""):
        return {"found": False, "error": "article_id must look like KB-007"}
    article = ARTICLES.get(article_id)
    if not article:
        return {"found": False, "article_id": article_id}
    return {"found": True, "article_id": article_id, "title": article["title"], "category": article["category"],
            "language": article["language"], "content": article["content"]}


if __name__ == "__main__":
    mcp.run(transport="stdio")
