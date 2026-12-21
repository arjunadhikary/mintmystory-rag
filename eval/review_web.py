"""Lightweight browser UI to review eval/qa_manual_review.csv (20 rows) in ~2 minutes."""

from __future__ import annotations

import csv
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from eval_qa import compute_cohens_kappa

CSV_PATH = Path("eval/qa_manual_review.csv")

REVIEW_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>MintMyStory — 20-Row Judge Review</title>
  <style>
    * { box-sizing: border-box; }
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
           max-width: 820px; margin: 2rem auto; padding: 0 1rem 4rem;
           background: #fafafa; color: #18181b; }
    header { display: flex; justify-content: space-between; align-items: center;
             margin-bottom: 1rem; }
    h1 { font-size: 1.3rem; margin: 0; }
    .prog { font-weight: 600; color: #52525b; }
    .card { background: #fff; border: 1px solid #e4e4e7; border-radius: 12px;
            padding: 1.25rem; box-shadow: 0 2px 10px rgba(0,0,0,0.04); }
    .label { font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
             letter-spacing: 0.05em; color: #71717a; margin-top: 1rem; margin-bottom: 0.25rem; }
    .label:first-child { margin-top: 0; }
    .q { font-size: 1.1rem; font-weight: 700; }
    .ans { font-size: 0.96rem; line-height: 1.55; white-space: pre-wrap; background: #f8fafc;
           padding: 0.85rem; border-radius: 8px; border: 1px solid #e2e8f0; }
    .judge { font-size: 0.9rem; color: #166534; background: #f0fdf4; padding: 0.7rem;
             border-radius: 8px; border: 1px solid #bbf7d0; }
    .urls a { display: block; margin-bottom: 0.3rem; color: #2563eb;
              font-size: 0.85rem; word-break: break-all; }
    .btns { display: flex; gap: 0.75rem; margin-top: 1.25rem; }
    button { flex: 1; padding: 0.8rem 1rem; border-radius: 10px; border: 0; cursor: pointer;
             font-weight: 700; font-size: 0.95rem; }
    .yes { background: #16a34a; color: #fff; }
    .no { background: #dc2626; color: #fff; }
    .nav { margin-top: 0.75rem; display: flex; justify-content: space-between; }
    .ghost { flex: 0; padding: 0.5rem 0.9rem; background: #fff; color: #3f3f46;
             border: 1px solid #d4d4d8; font-weight: 600; font-size: 0.85rem; }
    .summary { background: #f0fdf4; border: 1px solid #86efac; border-radius: 12px;
               padding: 1.25rem; margin-top: 1rem; }
  </style>
</head>
<body>
  <header>
    <h1>QA Faithfulness Manual Review (20 rows)</h1>
    <div class="prog" id="prog">Loading...</div>
  </header>
  <div id="app"></div>
  <script>
    let rows = [];
    let idx = 0;

    async function load() {
      const r = await fetch('/api/rows');
      const data = await r.json();
      rows = data.rows;
      const firstUnlabeled = rows.findIndex(x => !x.human_faithful);
      idx = firstUnlabeled === -1 ? 0 : firstUnlabeled;
      render(data.stats);
    }

    function render(stats) {
      const done = rows.filter(r => r.human_faithful).length;
      document.getElementById('prog').textContent = `Reviewed: ${done} / ${rows.length}`;
      const app = document.getElementById('app');

      if (done === rows.length && stats) {
        app.innerHTML = `<div class="summary">
          <h2>All ${rows.length} rows reviewed!</h2>
          <p><strong>Exact Agreement:</strong> ${(stats.agreement * 100).toFixed(1)}%</p>
          <p><strong>Cohen's Kappa:</strong> ${stats.cohens_kappa.toFixed(3)}</p>
          <p>Saved directly to <code>eval/qa_manual_review.csv</code>.</p>
          <button class="ghost" onclick="idx=0; render(null)">Review rows again</button>
        </div>`;
        return;
      }

      const r = rows[idx];
      const urls = (r.cited_urls || '').split(';').map(u => u.trim()).filter(Boolean)
        .map(u => `<a href="${u}" target="_blank" rel="noopener">${u}</a>`).join('');

      app.innerHTML = `
        <div class="card">
          <div class="label">Question (${r.query_id})</div>
          <div class="q">${esc(r.query)}</div>
          <div class="label">Assistant Answer</div>
          <div class="ans">${esc(r.answer)}</div>
          <div class="label">Cited URLs</div>
          <div class="urls">${urls || 'None'}</div>
          <div class="label">Groq Judge Verdict (${r.judge_faithful})</div>
          <div class="judge">${esc(r.judge_explanation)}</div>
          <div class="btns">
            <button class="yes" onclick="mark('true')">✓ Faithful (True)</button>
            <button class="no" onclick="mark('false')">✗ Hallucinated (False)</button>
          </div>
          <div class="nav">
            <button class="ghost" onclick="idx=Math.max(0, idx-1); render(null)">← Prev</button>
            <span style="color:#71717a;font-size:0.85rem;">Row ${idx + 1} of ${rows.length}</span>
            <button class="ghost" onclick="idx=Math.min(rows.length-1, idx+1); render(null)">
              Next →
            </button>
          </div>
        </div>
      `;
    }

    async function mark(val) {
      const r = rows[idx];
      const res = await fetch('/api/mark', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query_id: r.query_id, human_faithful: val })
      });
      const data = await res.json();
      rows[idx].human_faithful = val;
      const next = rows.findIndex((x, i) => i > idx && !x.human_faithful);
      if (next !== -1) idx = next;
      else if (idx + 1 < rows.length) idx += 1;
      render(data.stats);
    }

    function esc(s) {
      return (s || '').replace(/[&<>"']/g, m => ({
        '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'
      }[m]));
    }
    load();
  </script>
</body>
</html>
"""


class MarkRequest(BaseModel):
    query_id: str
    human_faithful: str


def _read_rows() -> tuple[list[str], list[dict[str, str]]]:
    if not CSV_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail=f"{CSV_PATH} not found. Run make eval-qa first.",
        )
    with CSV_PATH.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    return fields, rows


def _compute_stats(rows: list[dict[str, str]]) -> dict[str, float] | None:
    pairs: list[tuple[bool, bool]] = []
    for r in rows:
        hf = (r.get("human_faithful") or "").strip().lower()
        jf = (r.get("judge_faithful") or "").strip().lower()
        if hf in ("true", "false") and jf in ("true", "false"):
            pairs.append((jf == "true", hf == "true"))
    if len(pairs) < len(rows):
        return None
    return compute_cohens_kappa(pairs)


def build_review_app() -> FastAPI:
    app = FastAPI(title="MintMyStory QA Review UI")

    @app.get("/", response_class=HTMLResponse)
    def home() -> HTMLResponse:
        return HTMLResponse(content=REVIEW_HTML)

    @app.get("/api/rows")
    def get_rows() -> dict[str, object]:
        _, rows = _read_rows()
        return {"rows": rows, "stats": _compute_stats(rows)}

    @app.post("/api/mark")
    def mark_row(req: MarkRequest) -> dict[str, object]:
        fields, rows = _read_rows()
        for r in rows:
            if r["query_id"] == req.query_id:
                r["human_faithful"] = req.human_faithful
                break
        with CSV_PATH.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return {"ok": True, "stats": _compute_stats(rows)}

    return app


def main() -> None:
    print("Starting QA Manual Review UI at http://127.0.0.1:8002")
    uvicorn.run(build_review_app(), host="127.0.0.1", port=8002)


if __name__ == "__main__":
    main()
