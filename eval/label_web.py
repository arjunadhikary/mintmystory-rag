"""Lightweight browser UI for fast human-in-the-loop labeling into eval/labels.jsonl."""

from __future__ import annotations

import json
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from mintmystory_rag.config import get_settings
from mintmystory_rag.embeddings import create_embedder
from mintmystory_rag.retrieval import retrieve_chunks
from mintmystory_rag.schemas import Chunk
from mintmystory_rag.storage import SQLiteIndexStore

DEFAULT_QUERIES: list[str] = [
    # Bucket 1: Pricing, Features, FAQ & Comparisons (16)
    "What pricing plans does MintMyStory offer?",
    "How many free stories can I create before paying?",
    "How does the token system work?",
    "Can I edit the story text and illustrations after the AI generates it?",
    "What formats can I download my storybook in for printing?",
    "Do you use or train your AI on my child's personal photos?",
    "Do you allow deepfakes or face swaps?",
    "How does MintMyStory keep generated stories safe for children?",
    "Can teachers use MintMyStory in the classroom?",
    "How does MintMyStory help with ADHD-friendly stories?",
    "What is character anchoring and how does it work?",
    "How does MintMyStory compare to Wonderbly?",
    "How is MintMyStory different from Canva for making storybooks?",
    "How many pages are in a typical MintMyStory book?",
    "What is your refund policy?",
    "Can I create stories for teens or adults, or is it only for young kids?",
    # Bucket 2: Public Stories & Series Discovery (22)
    "What story series exist on MintMyStory?",
    "Tell me about Maya's Starlight Adventures series.",
    "Do you have a story about a dragon who bakes cinnamon treats?",
    "Is there a story about a little star who lost her spark?",
    "Do you have any stories about outer space or the moon festival?",
    "Are there any stories about Hanukkah?",
    "Do you have a story about a magic library under the sea?",
    "Is there a story about a boy with a golden compass coming home?",
    "Do you have a funny potty-training astronaut story for a toddler?",
    "Are there any stories about a secret garden with a grandparent?",
    "Do you have a story about a glowing forest?",
    "Is there a science adventure story for kids?",
    "Do you have a story about an autumn apple harvest?",
    "Are there any Spanish-language stories in the catalog?",
    "Do you have a birthday story for a 2-year-old?",
    "Is there a funny animal story suitable for a 3-year-old toddler?",
    "Do you have a story about a boy who sings without saying a word?",
    "Is there a story about a giant cake dream?",
    "Do you have a story about copper threads in Iron Harbor City?",
    "Is there a story about an AI rescue adventure?",
    "Do you have a story about a baby smile quest?",
    "Is there a story about overcoming fear and finding courage?",
    # Bucket 3: Out-of-Scope / Refusal Traps (12)
    "What is the weather on Mars today?",
    "Who won the FIFA World Cup in 2022?",
    "What is the current stock price of Nvidia?",
    "Can you write me a Python script to sort a linked list?",
    "What is MintMyStory's annual revenue and valuation?",
    "What is the phone number for MintMyStory's Luxembourg office?",
    "Does MintMyStory offer a $499/month Enterprise White-Label API plan?",
    "Do you have an official Harry Potter and Hogwarts storybook in your catalog?",
    "Can MintMyStory ship printed hardcover books to Antarctica in 24 hours?",
    "Does MintMyStory integrate directly with Shopify and Salesforce CRM?",
    "Who is the CEO of OpenAI?",
    "How do I bake sourdough bread from scratch?",
]

LABELS_PATH = Path("eval/labels.jsonl")

HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MintMyStory RAG — Label Studio</title>
  <style>
    * { box-sizing: border-box; }
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
           max-width: 960px; margin: 1.5rem auto; padding: 0 1rem 4rem;
           background: #fafafa; color: #18181b; }
    header { display: flex; justify-content: space-between; align-items: center;
             margin-bottom: 1rem; }
    h1 { font-size: 1.35rem; margin: 0; }
    .prog { font-weight: 600; color: #3f3f46; font-size: 0.95rem; }
    .bar-bg { width: 100%; height: 8px; background: #e4e4e7; border-radius: 999px;
              overflow: hidden; margin-bottom: 1.25rem; }
    .bar-fill { height: 100%; background: #16a34a; transition: width 0.2s; }
    .qbox { display: flex; gap: 0.5rem; margin-bottom: 1rem; }
    .qbox input { flex: 1; padding: 0.75rem 0.9rem; font-size: 1.05rem; font-weight: 500;
                  border: 1px solid #d4d4d8; border-radius: 8px; background: #fff; }
    .actions { display: flex; gap: 0.6rem; flex-wrap: wrap; position: sticky; top: 0;
               background: #fafafa; padding: 0.75rem 0; z-index: 10;
               border-bottom: 1px solid #e4e4e7; margin-bottom: 1rem; }
    button { padding: 0.65rem 1.1rem; border-radius: 8px; border: 0; cursor: pointer;
             font-weight: 600; font-size: 0.92rem; }
    .primary { background: #18181b; color: #fff; }
    .warn { background: #fef3c7; color: #92400e; border: 1px solid #fde68a; }
    .ghost { background: #fff; color: #3f3f46; border: 1px solid #d4d4d8; }
    button:disabled { opacity: 0.45; cursor: default; }
    .card { display: flex; gap: 0.85rem; background: #fff; border: 2px solid #e4e4e7;
            border-radius: 10px; padding: 0.9rem 1rem; margin-bottom: 0.7rem;
            cursor: pointer; transition: border-color 0.12s, background 0.12s; }
    .card:hover { border-color: #a1a1aa; }
    .card.selected { border-color: #16a34a; background: #f0fdf4; }
    .card input[type=checkbox] { width: 18px; height: 18px; margin-top: 2px; flex-shrink: 0; }
    .meta { display: flex; gap: 0.5rem; align-items: center; flex-wrap: wrap;
            margin-bottom: 0.35rem; }
    .badge { font-size: 0.72rem; font-weight: 700; padding: 0.15rem 0.5rem;
             border-radius: 999px; text-transform: uppercase; }
    .site_page { background: #dbeafe; color: #1e40af; }
    .story { background: #f3e8ff; color: #6b21a8; }
    .series { background: #dcfce7; color: #166534; }
    .title { font-weight: 700; font-size: 0.98rem; }
    .sec { color: #71717a; font-size: 0.85rem; }
    .url { color: #2563eb; font-size: 0.8rem; margin-bottom: 0.4rem; word-break: break-all; }
    .txt { font-size: 0.9rem; line-height: 1.45; color: #27272a; white-space: pre-wrap; }
    .status { font-size: 0.88rem; color: #16a34a; margin-left: auto; align-self: center; }
  </style>
</head>
<body>
  <header>
    <h1>MintMyStory RAG — Fast Labeler</h1>
    <div class="prog" id="prog">Loading...</div>
  </header>
  <div class="bar-bg"><div class="bar-fill" id="bar" style="width:0%"></div></div>
  <div class="qbox">
    <input id="qinput" placeholder="Type or edit query..." />
    <button class="ghost" onclick="loadPool()">Search Pool</button>
  </div>
  <div class="actions">
    <button class="primary" id="saveBtn" onclick="saveLabel(false)">
      Save Selected &amp; Next →
    </button>
    <button class="warn" onclick="saveLabel(true)">
      Out-of-Scope (Refusal) &amp; Next →
    </button>
    <button class="ghost" onclick="nextQueue()">Skip</button>
    <span class="status" id="status"></span>
  </div>
  <div id="list"></div>
  <script>
    let queue = [];
    let qIdx = 0;
    let totalLabeled = 0;
    let totalTarget = 50;
    let selected = new Set();

    async function init() {
      const r = await fetch('/api/state');
      const data = await r.json();
      queue = data.remaining_queries;
      totalLabeled = data.labeled_count;
      totalTarget = Math.max(data.total_queries, totalLabeled);
      updateProgress();
      if (queue.length > 0) {
        document.getElementById('qinput').value = queue[0];
        await loadPool();
      } else {
        document.getElementById('list').innerHTML =
          '<p>All 50 queries labeled! Type a custom query above or run <code>make eval</code>.</p>';
      }
    }

    function updateProgress() {
      document.getElementById('prog').textContent =
        `Labeled: ${totalLabeled} / ${totalTarget} (${queue.length - qIdx} left in queue)`;
      const pct = Math.min(100, Math.round((totalLabeled / totalTarget) * 100));
      document.getElementById('bar').style.width = pct + '%';
    }

    async function loadPool() {
      const query = document.getElementById('qinput').value.trim();
      if (!query) return;
      selected.clear();
      document.getElementById('list').innerHTML = '<p>Searching BM25 + Gemini Dense pool...</p>';
      const r = await fetch('/api/pool', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query })
      });
      const data = await r.json();
      const html = data.candidates.map((c, i) => `
        <div class="card" id="card_${c.chunk_id}" onclick="toggle('${c.chunk_id}')">
          <input type="checkbox" id="cb_${c.chunk_id}"
                 onclick="event.stopPropagation(); toggle('${c.chunk_id}')" />
          <div>
            <div class="meta">
              <span class="badge ${c.source_type}">${c.source_type}</span>
              <span class="title">${i + 1}. ${escapeHtml(c.title)}</span>
              <span class="sec">(${escapeHtml(c.section)})</span>
            </div>
            <div class="url">${escapeHtml(c.url)}</div>
            <div class="txt">${escapeHtml(c.text)}</div>
          </div>
        </div>
      `).join('');
      document.getElementById('list').innerHTML = html || '<p>No candidates found.</p>';
    }

    function toggle(cid) {
      const cb = document.getElementById('cb_' + cid);
      const card = document.getElementById('card_' + cid);
      if (selected.has(cid)) {
        selected.delete(cid);
        cb.checked = false;
        card.classList.remove('selected');
      } else {
        selected.add(cid);
        cb.checked = true;
        card.classList.add('selected');
      }
    }

    async function saveLabel(expectRefusal) {
      const query = document.getElementById('qinput').value.trim();
      if (!query) return;
      if (!expectRefusal && selected.size === 0) {
        alert('Select at least one chunk, or click "Out-of-Scope (Refusal)".');
        return;
      }
      const r = await fetch('/api/save', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query,
          gold_chunk_ids: expectRefusal ? [] : Array.from(selected),
          expect_refusal: expectRefusal
        })
      });
      const data = await r.json();
      totalLabeled = data.labeled_count;
      document.getElementById('status').textContent = `Saved ${data.query_id}!`;
      nextQueue();
    }

    async function nextQueue() {
      qIdx += 1;
      updateProgress();
      if (qIdx < queue.length) {
        document.getElementById('qinput').value = queue[qIdx];
        await loadPool();
        window.scrollTo({ top: 0, behavior: 'smooth' });
      } else {
        document.getElementById('qinput').value = '';
        document.getElementById('list').innerHTML =
          '<h3>All done! Run <code>make eval</code> in your terminal.</h3>';
      }
    }

    function escapeHtml(s) {
      return (s || '').replace(/[&<>"']/g, m => ({
        '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'
      }[m]));
    }

    init();
  </script>
</body>
</html>
"""


class PoolRequest(BaseModel):
    query: str


class SaveLabelRequest(BaseModel):
    query: str
    gold_chunk_ids: list[str]
    expect_refusal: bool = False


def _load_existing_queries(path: Path) -> list[str]:
    if not path.exists():
        return []
    queries: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            queries.append(json.loads(line)["query"])
    return queries


def build_label_app() -> FastAPI:
    settings = get_settings()
    store = SQLiteIndexStore(settings.sqlite_db_path)
    chunks, embeddings = store.load_chunks_and_embeddings()
    if not chunks:
        raise RuntimeError(f"Index {settings.sqlite_db_path} is empty.")
    embedder = create_embedder(settings)

    app = FastAPI(title="MintMyStory RAG Labeler")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(content=HTML_PAGE)

    @app.get("/api/state")
    def state() -> dict[str, object]:
        existing = _load_existing_queries(LABELS_PATH)
        existing_lower = {q.strip().lower() for q in existing}
        remaining = [q for q in DEFAULT_QUERIES if q.strip().lower() not in existing_lower]
        return {
            "labeled_count": len(existing),
            "total_queries": len(DEFAULT_QUERIES),
            "remaining_queries": remaining,
        }

    @app.post("/api/pool")
    def pool(req: PoolRequest) -> dict[str, object]:
        bm25_hits = retrieve_chunks(req.query, chunks, mode="bm25", top_k=8)
        dense_hits = retrieve_chunks(
            req.query,
            chunks,
            mode="dense",
            top_k=8,
            embedder=embedder,
            chunk_embeddings=embeddings,
        )
        merged: list[Chunk] = []
        seen: set[str] = set()
        for pair in zip(bm25_hits, dense_hits, strict=False):
            for scored in pair:
                if scored.chunk.chunk_id not in seen:
                    seen.add(scored.chunk.chunk_id)
                    merged.append(scored.chunk)
        return {
            "candidates": [
                {
                    "chunk_id": c.chunk_id,
                    "source_type": c.source_type,
                    "title": c.title,
                    "section": c.section,
                    "url": c.url,
                    "text": c.text,
                }
                for c in merged
            ]
        }

    @app.post("/api/save")
    def save(req: SaveLabelRequest) -> dict[str, object]:
        if not req.expect_refusal and not req.gold_chunk_ids:
            raise HTTPException(status_code=400, detail="Need gold_chunk_ids or expect_refusal")
        existing = _load_existing_queries(LABELS_PATH)
        qid = f"q_{len(existing) + 1:03d}"
        record = {
            "query_id": qid,
            "query": req.query.strip(),
            "gold_chunk_ids": req.gold_chunk_ids,
            "expect_refusal": req.expect_refusal,
        }
        LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LABELS_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return {"query_id": qid, "labeled_count": len(existing) + 1}

    return app


def main() -> None:
    print("Starting MintMyStory RAG Labeler at http://127.0.0.1:8001")
    uvicorn.run(build_label_app(), host="127.0.0.1", port=8001)


if __name__ == "__main__":
    main()
