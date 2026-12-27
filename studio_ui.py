#!/usr/bin/env python3
"""Lightweight local web dashboard for the Ayara Agent Studio.

Serves a clean dark-mode single-page dashboard on port 8000 using only Python's
built-in ``http.server`` (zero heavy dependencies).

Endpoints:
    GET    /                       serve the dashboard HTML
    GET    /api/outputs            list downloadable files in outputs/
    GET    /outputs/<name>         download a generated file
    POST   /api/run                run a goal (JSON: {goal, repo})

Usage:
    python studio_ui.py
    # then open http://127.0.0.1:8000
"""

from __future__ import annotations

import json
import mimetypes
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from core.repo_connector import prepare_target_repo
from core.studio_orchestrator import run_studio_goal

HOST = os.getenv("AYARA_HOST", "127.0.0.1")
PORT = 8000
OUTPUTS_DIR = Path("outputs")
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Ayara Agent Studio</title>
<style>
  :root {
    --bg: #0b0e14;
    --panel: #131a26;
    --border: #243042;
    --text: #e8eaf2;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent-hover: #7dd3fc;
    --danger: #f87171;
    --success: #4ade80;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { height: 100%; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  .container { max-width: 980px; margin: 0 auto; padding: 24px; }
  header {
    display: flex; align-items: center; gap: 14px; padding: 20px 0 10px;
    border-bottom: 1px solid var(--border);
  }
  .brand {
    font-size: 1.25rem; font-weight: 700; letter-spacing: -0.5px;
    background: linear-gradient(90deg, var(--accent), #818cf8);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }
  .tag { color: var(--muted); font-size: 0.85rem; }
  main { padding: 24px 0; }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 24px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.35);
  }
  .grid { display: grid; gap: 16px; }
  @media (min-width: 640px) { .grid { grid-template-columns: 1fr 320px; } }
  label { display: block; font-size: 0.85rem; color: var(--muted); margin-bottom: 6px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.4px; }
  textarea, input[type="text"] {
    width: 100%; background: #0d1320; border: 1px solid var(--border);
    color: var(--text); border-radius: 8px; padding: 10px 12px; font-size: 1rem;
    font-family: inherit; resize: vertical;
  }
  textarea:focus, input[type="text"]:focus { outline: 2px solid var(--accent); border-color: transparent; }
  textarea { min-height: 150px; }
  .row { display: flex; gap: 12px; align-items: flex-end; margin-top: 8px; }
  button {
    align-self: flex-end;
    background: var(--accent); color: #01121c; border: none; border-radius: 8px;
    padding: 10px 20px; font-size: 1rem; font-weight: 700; cursor: pointer;
    white-space: nowrap;
  }
  button:hover { background: var(--accent-hover); }
  button:disabled { opacity: 0.55; cursor: not-allowed; }
  .result { margin-top: 24px; display: none; }
  .result.visible { display: block; }
  .badge {
    display: inline-block; font-size: 0.75rem; font-weight: 700; padding: 2px 8px;
    border-radius: 6px; margin-right: 8px; text-transform: uppercase; letter-spacing: 0.3px;
  }
  .badge-route { background: #1e3a5f; color: var(--accent); }
  .badge-ok { background: #0d3b1f; color: var(--success); }
  .badge-bad { background: #4a1818; color: var(--danger); }
  .muted { color: var(--muted); font-size: 0.9rem; }
  .error-box { color: var(--danger); background: #3b1414; border: 1px solid #5a2424;
               border-radius: 8px; padding: 12px; margin-top: 8px; }
</style>
</head>
<body>

<div class="container">
  <header>
    <div class="brand">AYARA<span style="color:var(--muted); font-weight:500;"> AGENT STUDIO</span></div>
    <div class="tag">&middot; Milestone 5 &middot; Meta-Planner &middot; Local Dashboard</div>
  </header>
  <main>
    <div class="card">
      <div class="grid">
        <div>
          <label for="goal">Goal</label>
          <textarea id="goal" placeholder="e.g. add a health-check endpoint to the API"></textarea>
          <div class="row">
            <input type="text" id="repo" placeholder="Target repo path or GitHub URL (optional, defaults to .)">
            <button id="runBtn">Run</button>
          </div>
          <p class="muted" style="margin-top:8px;">Engineering tasks run on an isolated <code>studio-auto/&lt;timestamp&gt;</code> branch &mdash; the target repo's default branch is never touched.</p>
        </div>

        <div class="card" style="margin-top: 24px; grid-column: 1 / -1;">
          <h3 style="margin: -8px -8px 16px; padding: 8px 12px; background: var(--panel); border-bottom: 1px solid var(--border);">Command & Meta-Planner</h3>
          <div style="min-height: 80px;">
            <textarea id="command" placeholder="Send plain-English message, /approve, /status, or /qa" style="width:100%;height:80px;background:#0d1320;border:1px solid var(--border);color:var(--text);padding:8px;font-size:0.9rem;"></textarea>
            <div style="margin-top:8px;display:flex;gap:8px;">
              <button id="analyzeBtn" class="btn-primary" style="flex:1;">Analyze</button>
              <button id="approveBtn" style="flex:1;display:none;">Approve & Execute</button>
              <button id="statusBtn" style="flex:1;display:none;">Status</button>
              <button id="qaBtn" style="flex:1;display:none;">QA</button>
            </div>
          </div>
          <div id="plannerResult" style="margin-top:12px; max-height: 200px; overflow:auto; border-top: 1px solid var(--border); padding-top: 12px;">
            <em>Enter a command above to see analysis...</em>
          </div>
        </div>

        <div class="result" id="result">
          <div style="display:flex; gap:8px; align-items:center; margin-bottom:10px;">
            <span id="badgeRoute" class="badge badge-route">route</span>
            <span id="badgeStatus" class="badge badge-ok">success</span>
          </div>
          <div id="summary" style="margin-bottom:10px; white-space:pre-wrap;"></div>
          <div class="artifacts">
            <div style="font-size:0.85rem; color:var(--muted); margin-bottom:6px;">Artifacts</div>
            <ul id="artifacts"></ul>
          </div>
          <div id="error" class="error-box"></div>
        </div>
      </div>
    </div>
  </main>
</div>
<script>
  const goalEl = document.getElementById('goal');
  const repoEl = document.getElementById('repo');
  const runBtn = document.getElementById('runBtn');
  const resultEl = document.getElementById('result');
  const badgeRoute = document.getElementById('badgeRoute');
  const badgeStatus = document.getElementById('badgeStatus');
  const summaryEl = document.getElementById('summary');
  const artifactsEl = document.getElementById('artifacts');
  const errorEl = document.getElementById('error');

  function setLoading(loading) {
    runBtn.disabled = loading;
    runBtn.textContent = loading ? 'Running\u2026' : 'Run';
    resultEl.classList.remove('visible');
    errorEl.textContent = '';
  }

  async function listOutputs() {
    try {
      const res = await fetch('/api/outputs');
      if (!res.ok) return;
      const files = await res.json();
    } catch (e) { /* ignore */ }
  }

  runBtn.addEventListener('click', async () => {
    const goal = goalEl.value.trim();
    if (!goal) { goalEl.focus(); return; }
    setLoading(true);
    try {
      const res = await fetch('/api/run', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ goal, repo: repoEl.value.trim() }),
      });
      const data = await res.json();
      badgeRoute.textContent = (data.route || '').toUpperCase();
      badgeRoute.className = 'badge badge-route';
      badgeStatus.textContent = (data.status || 'unknown').toUpperCase();
      badgeStatus.className = data.status === 'success' ? 'badge badge-ok' : 'badge badge-bad';
      summaryEl.textContent = data.summary || '(no summary)';
      errorEl.textContent = data.error || '';
      artifactsEl.innerHTML = '';
      (data.artifacts || []).forEach(a => {
        const li = document.createElement('li');
        const name = a.name || a;
        const url = a.url;
        li.textContent = name + ' ';
        if (url) {
          const link = document.createElement('a');
          link.href = url;
          link.download = name;
          link.textContent = 'Download';
          li.appendChild(link);
        } else {
          const span = document.createElement('span');
          span.style.color = 'var(--muted)';
          span.style.fontSize = '0.8rem';
          span.textContent = '(repo artifact)';
          li.appendChild(span);
        }
        artifactsEl.appendChild(li);
      });
      resultEl.classList.add('visible');
      resultEl.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    } catch (e) {
      errorEl.textContent = 'Request failed: ' + e.message;
    } finally {
      setLoading(false);
    }
  });

  listOutputs();
</script>
</body>
</html>"""

class StudioHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the studio dashboard."""

    server_version = "AyaraStudio/1.0"

    def log_message(self, fmt, *args):  # quiet default logging
        return

    # ------------------------------------------------------------------ GET
    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"

        if path in ("/", "/index"):
            self._serve_html()
        elif path == "/api/outputs":
            self._list_outputs()
        elif path.startswith("/outputs/"):
            name = path[len("/outputs/"):]
            self._serve_file(name)
        else:
            self._send_json(404, {"error": "not found"})

    # ------------------------------------------------------------------ POST
    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"

        if path == "/api/run":
            self._handle_run()
        elif path == "/api/plan":
            self._handle_plan()
        elif path == "/api/approve":
            self._handle_approve()
        elif path == "/api/qa":
            self._handle_qa()
        else:
            self._send_json(404, {"error": "not found"})

    # ------------------------------------------------------------------ handlers
    def _serve_html(self):
        body = HTML.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _list_outputs(self):
        files = []
        if OUTPUTS_DIR.is_dir():
            for p in sorted(OUTPUTS_DIR.iterdir()):
                if p.is_file():
                    files.append({
                        "name": p.name,
                        "url": f"/outputs/{p.name}",
                        "size": p.stat().st_size,
                    })
        self._send_json(200, files)

    def _serve_file(self, name):
        # Prevent path traversal.
        target = (OUTPUTS_DIR / name).resolve()
        if not str(target).startswith(str(OUTPUTS_DIR.resolve())) or not target.is_file():
            self._send_json(404, {"error": "not found"})
            return
        data = target.read_bytes()
        ctype, _ = mimetypes.guess_type(str(target))
        self.send_response(200)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.end_headers()
        self.wfile.write(data)

    def _handle_run(self):
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self._send_json(400, {"error": "invalid JSON body"})
            return

        goal = payload.get("goal", "")
        repo = payload.get("repo", "") or "."
        if not goal:
            self._send_json(400, {"error": "goal is required"})
            return

        try:
            target = prepare_target_repo(repo)
            result = run_studio_goal(goal, repo_root=target)
        except Exception as exc:  # noqa: BLE001
            self._send_json(500, {"error": str(exc)})
            return

        # Normalize artifacts into {name, url} pairs for downloadable files.
        artifacts = []
        for art in result.get("artifacts", []):
            p = Path(art)
            name = p.name
            entry = {"name": name}
            # Offer a download link only for files under outputs/.
            try:
                if p.resolve().is_relative_to(OUTPUTS_DIR.resolve()):
                    entry["url"] = f"/outputs/{name}"
            except AttributeError:
                pass
            artifacts.append(entry)

        self._send_json(200, {
            "route": result.get("route"),
            "status": result.get("status"),
            "summary": result.get("summary", ""),
            "error": result.get("error"),
            "artifacts": artifacts,
        })

    # ------------------------------------------------------------------ plan handler
    def _handle_plan(self):
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self._send_json(400, {"error": "invalid JSON body"})
            return

        command = payload.get("command", "")
        if not command:
            self._send_json(400, {"error": "command is required"})
            return

        from core.meta_planner import MetaPlanner
        planner = MetaPlanner()
        blueprint = planner.analyze_discussion(command)
        self._send_json(200, {"blueprint": blueprint})

    # ------------------------------------------------------------------ approve handler
    def _handle_approve(self):
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self._send_json(400, {"error": "invalid JSON body"})
            return

        command = payload.get("command", "")
        if not command:
            self._send_json(400, {"error": "command is required"})
            return

        from core.meta_planner import MetaPlanner
        from core.studio_orchestrator import run_studio_goal
        planner = MetaPlanner()
        try:
            blueprint = planner.approve_blueprint(command)
            result = planner.execute_blueprint(blueprint)
            self._send_json(200, {"blueprint": blueprint, "result": result})
        except PermissionError as exc:
            self._send_json(403, {"error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})

    # ------------------------------------------------------------------ qa handler
    def _handle_qa(self):
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError:
            self._send_json(400, {"error": "invalid JSON body"})
            return

        from core.live_qa_upgrader import LiveQAUpgrader
        qa = LiveQAUpgrader()
        results = qa.run_all_scenarios()
        self._send_json(200, {"results": results})

    # ------------------------------------------------------------------ helpers
    def _send_json(self, status: int, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), StudioHandler)
    print(f"Ayara Studio dashboard: http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

