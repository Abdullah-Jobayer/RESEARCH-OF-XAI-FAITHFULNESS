import argparse
import functools
import http.server
import json
import shutil
import socketserver
from pathlib import Path
import webbrowser

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
BUNDLE_DIR = OUTPUTS_DIR / "localhost_bundle"


def collect_outputs(outputs_dir: Path, bundle_dir: Path) -> dict:
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    allowed_exts = {".csv", ".json", ".png", ".md", ".txt"}
    items = []

    for src in sorted(outputs_dir.rglob("*")):
        # Avoid recursing into the bundle folder itself
        if src.is_dir() or BUNDLE_DIR in src.parents:
            continue
        if src.suffix.lower() not in allowed_exts:
            continue

        rel = src.relative_to(outputs_dir)
        dst = bundle_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

        items.append({
            "rel_path": rel.as_posix(),
            "name": src.name,
            "ext": src.suffix.lower(),
            "size_bytes": src.stat().st_size,
            "url": f"/files/{rel.as_posix()}",
        })

    manifest = {
        "total_files": len(items),
        "items": items,
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


VIEWER_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>CheXpert Replication Outputs — Localhost Viewer</title>
  <style>
    body { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; display: flex; height: 100vh; }
    aside { width: 360px; background: #1e293b; border-right: 1px solid #334155; overflow-y: auto; padding: 14px; box-sizing: border-box; }
    main { flex: 1; overflow-y: auto; padding: 20px 28px; box-sizing: border-box; }
    h1 { font-size: 1.15rem; margin: 0 0 6px 0; color: #f8fafc; }
    .meta { font-size: 0.8rem; color: #94a3b8; margin-bottom: 12px; }
    input[type="search"] { width: 100%; padding: 8px 10px; border-radius: 6px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; margin-bottom: 12px; box-sizing: border-box; }
    .file-btn { display: block; width: 100%; text-align: left; background: transparent; border: none; color: #cbd5e1; padding: 7px 9px; border-radius: 6px; cursor: pointer; font-size: 0.83rem; word-break: break-all; }
    .file-btn:hover { background: #334155; color: #fff; }
    .file-btn.active { background: #2563eb; color: #fff; }
    .badge { display: inline-block; font-size: 0.7rem; padding: 1px 6px; border-radius: 4px; background: #334155; color: #93c5fd; margin-right: 6px; text-transform: uppercase; }
    table { border-collapse: collapse; width: 100%; font-size: 0.85rem; background: #1e293b; }
    th, td { border: 1px solid #334155; padding: 6px 10px; text-align: left; }
    th { background: #0f172a; position: sticky; top: 0; color: #f8fafc; }
    pre { background: #1e293b; border: 1px solid #334155; padding: 14px; border-radius: 8px; overflow-x: auto; white-space: pre-wrap; font-size: 0.85rem; }
    img { max-width: 100%; height: auto; border-radius: 8px; border: 1px solid #334155; background: #fff; }
    .toolbar { display: flex; align-items: center; justify-content: space-between; margin-bottom: 14px; gap: 12px; }
    a.raw-link { color: #60a5fa; text-decoration: none; font-size: 0.88rem; }
    a.raw-link:hover { text-decoration: underline; }
  </style>
</head>
<body>
  <aside>
    <h1>Outputs Explorer</h1>
    <div class="meta" id="summary">Loading manifest...</div>
    <input type="search" id="filter" placeholder="Filter by filename or folder (e.g. seed_2026, csv, png)..." />
    <div id="file-list"></div>
  </aside>
  <main>
    <div class="toolbar">
      <div id="current-title">Select a file from the left sidebar</div>
      <a id="raw-link" class="raw-link" href="#" target="_blank" style="display:none;">Open raw file</a>
    </div>
    <div id="viewer"></div>
  </main>
  <script>
    let allItems = [];
    const listEl = document.getElementById("file-list");
    const filterEl = document.getElementById("filter");
    const summaryEl = document.getElementById("summary");
    const titleEl = document.getElementById("current-title");
    const rawLinkEl = document.getElementById("raw-link");
    const viewerEl = document.getElementById("viewer");

    function parseCSV(text) {
      const lines = text.trim().split(/\\r?\\n/).filter(Boolean);
      return lines.map(line => {
        const cols = [];
        let cur = "", inQuotes = false;
        for (let i = 0; i < line.length; i++) {
          const ch = line[i];
          if (ch === '"') { inQuotes = !inQuotes; }
          else if (ch === ',' && !inQuotes) { cols.push(cur); cur = ""; }
          else { cur += ch; }
        }
        cols.push(cur);
        return cols;
      });
    }

    async function openItem(item, btnEl) {
      document.querySelectorAll(".file-btn").forEach(b => b.classList.remove("active"));
      if (btnEl) btnEl.classList.add("active");
      titleEl.textContent = item.rel_path;
      rawLinkEl.href = item.url;
      rawLinkEl.style.display = "inline";

      if (item.ext === ".png") {
        viewerEl.innerHTML = `<img src="${item.url}" alt="${item.name}" />`;
        return;
      }

      const resp = await fetch(item.url);
      const text = await resp.text();

      if (item.ext === ".csv") {
        const rows = parseCSV(text);
        if (!rows.length) { viewerEl.innerHTML = "<pre>(empty CSV)</pre>"; return; }
        const thead = "<thead><tr>" + rows[0].map(h => `<th>${h}</th>`).join("") + "</tr></thead>";
        const tbody = "<tbody>" + rows.slice(1).map(r => "<tr>" + r.map(c => `<td>${c}</td>`).join("") + "</tr>").join("") + "</tbody>";
        viewerEl.innerHTML = `<div style="overflow:auto; max-height:82vh;"><table>${thead}${tbody}</table></div>`;
      } else if (item.ext === ".json") {
        try {
          viewerEl.innerHTML = `<pre>${JSON.stringify(JSON.parse(text), null, 2)}</pre>`;
        } catch {
          viewerEl.innerHTML = `<pre>${text}</pre>`;
        }
      } else {
        viewerEl.innerHTML = `<pre>${text}</pre>`;
      }
    }

    function renderList() {
      const q = filterEl.value.trim().toLowerCase();
      const filtered = allItems.filter(it => it.rel_path.toLowerCase().includes(q));
      listEl.innerHTML = "";
      filtered.forEach((item, idx) => {
        const btn = document.createElement("button");
        btn.className = "file-btn";
        btn.innerHTML = `<span class="badge">${item.ext.slice(1)}</span>${item.rel_path}`;
        btn.onclick = () => openItem(item, btn);
        listEl.appendChild(btn);
        if (idx === 0 && !viewerEl.innerHTML) {
          openItem(item, btn);
        }
      });
    }

    filterEl.addEventListener("input", renderList);

    fetch("/api/manifest")
      .then(r => r.json())
      .then(data => {
        allItems = data.items || [];
        summaryEl.textContent = `${allItems.length} files bundled in outputs/localhost_bundle`;
        renderList();
      });
  </script>
</body>
</html>
"""


class OutputsHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, bundle_dir: Path, **kwargs):
        self.bundle_dir = bundle_dir
        super().__init__(*args, directory=str(bundle_dir), **kwargs)

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            raw = VIEWER_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if self.path.startswith("/api/manifest"):
            manifest_path = self.bundle_dir / "manifest.json"
            raw = manifest_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if self.path.startswith("/files/"):
            self.path = "/" + self.path[len("/files/"):]
            return super().do_GET()

        self.send_error(404, "Not Found")

    def log_message(self, format, *args):
        return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    manifest = collect_outputs(OUTPUTS_DIR, BUNDLE_DIR)
    print(f"Saved {manifest['total_files']} output files to: {BUNDLE_DIR}", flush=True)

    handler = functools.partial(OutputsHandler, bundle_dir=BUNDLE_DIR)
    socketserver.TCPServer.allow_reuse_address = True
    url = f"http://127.0.0.1:{args.port}/"

    with socketserver.TCPServer(("127.0.0.1", args.port), handler) as httpd:
        print(f"Serving outputs at {url} (Press Ctrl+C to stop)", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.", flush=True)


if __name__ == "__main__":
    main()
