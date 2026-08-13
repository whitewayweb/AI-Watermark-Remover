"""
Browser-based Web UI Server

Lightweight zero-dependency HTTP server allowing users to process images and videos
directly in any web browser at http://127.0.0.1:5000
"""

import os
import json
import urllib.parse
import webbrowser
from http.server import HTTPServer, BaseHTTPRequestHandler
import tempfile
from ai_watermark_remover.api import WatermarkRemover

REMOVER_ENGINE = None

WEB_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Watermark Remover - White Way Web</title>
    <style>
        :root {
            --bg: #0f172a;
            --card: #1e293b;
            --accent: #38bdf8;
            --accent-hover: #0284c7;
            --text: #f8fafc;
            --muted: #94a3b8;
            --border: #334155;
            --success: #22c55e;
        }
        body {
            margin: 0;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: var(--bg);
            color: var(--text);
            padding: 32px 16px;
            display: flex;
            justify-content: center;
        }
        .container {
            max-width: 640px;
            width: 100%;
        }
        .header {
            text-align: center;
            margin-bottom: 24px;
        }
        .header h1 {
            font-size: 26px;
            font-weight: 800;
            margin: 0 0 6px 0;
            color: #fff;
        }
        .header p {
            color: var(--muted);
            font-size: 14px;
            margin: 0;
        }
        .card {
            background-color: var(--card);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 28px;
            box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.4);
        }
        .form-group {
            margin-bottom: 20px;
        }
        label {
            display: block;
            font-size: 13px;
            font-weight: 600;
            margin-bottom: 8px;
            color: var(--muted);
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        input[type="file"], select {
            width: 100%;
            padding: 12px;
            border-radius: 8px;
            border: 1px solid var(--border);
            background-color: #0f172a;
            color: #fff;
            font-size: 14px;
            box-sizing: border-box;
        }
        button {
            width: 100%;
            padding: 14px;
            background-color: var(--accent);
            color: #0f172a;
            font-weight: 700;
            font-size: 15px;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            transition: all 0.2s ease;
        }
        button:hover {
            background-color: var(--accent-hover);
        }
        .result-box {
            margin-top: 24px;
            display: none;
            text-align: center;
        }
        .result-box img {
            max-width: 100%;
            border-radius: 8px;
            border: 1px solid var(--border);
            margin-bottom: 12px;
        }
        .download-btn {
            display: inline-block;
            padding: 10px 20px;
            background-color: var(--success);
            color: #fff;
            text-decoration: none;
            border-radius: 6px;
            font-weight: 600;
            font-size: 14px;
        }
        #status-log {
            margin-top: 16px;
            font-size: 13px;
            color: var(--accent);
            text-align: center;
        }
        .footer {
            margin-top: 32px;
            text-align: center;
            font-size: 13px;
            color: var(--muted);
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>AI Watermark Remover</h1>
            <p>Interactive Browser Interface by White Way Web</p>
        </div>
        <div class="card">
            <form id="uploadForm" enctype="multipart/form-data">
                <div class="form-group">
                    <label>Select Media File</label>
                    <input type="file" id="mediaFile" name="file" required>
                </div>
                <div class="form-group">
                    <label>Processing Action</label>
                    <select id="action" name="action">
                        <option value="visible">1. Remove Visible Watermark (Florence-2 + LaMA)</option>
                        <option value="metadata">2. Strip C2PA & EXIF Metadata</option>
                        <option value="invisible">3. Perturb Invisible Watermark (SynthID / FFT)</option>
                    </select>
                </div>
                <button type="submit">Process File Now</button>
            </form>
            <div id="status-log"></div>
            <div id="resultBox" class="result-box">
                <img id="resultPreview" src="" alt="Processed Output">
                <br>
                <a id="downloadLink" class="download-btn" download="cleaned_output.png">Download Processed Media</a>
            </div>
        </div>
        <div class="footer">
            Developed & Maintained by <strong>White Way Web</strong>
        </div>
    </div>
    <script>
        document.getElementById('uploadForm').addEventListener('submit', async function(e) {
            e.preventDefault();
            const fileInput = document.getElementById('mediaFile');
            const action = document.getElementById('action').value;
            const log = document.getElementById('status-log');
            const resultBox = document.getElementById('resultBox');

            if (!fileInput.files.length) return;

            log.innerText = "Processing media file via AI engine...";
            resultBox.style.display = 'none';

            const formData = new FormData();
            formData.append('file', fileInput.files[0]);
            formData.append('action', action);

            try {
                const response = await fetch('/api/process', {
                    method: 'POST',
                    body: formData
                });
                if (!response.ok) throw new Error("Processing failed");

                const blob = await response.blob();
                const url = URL.createObjectURL(blob);
                
                document.getElementById('resultPreview').src = url;
                document.getElementById('downloadLink').href = url;
                resultBox.style.display = 'block';
                log.innerText = "✓ Processing Complete!";
            } catch (err) {
                log.innerText = "Error: " + err.message;
            }
        });
    </script>
</body>
</html>
"""


class WebUIRequestHandler(BaseHTTPRequestHandler):
    """HTTP Handler for serving Web UI and REST API processing endpoints."""

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-type", "text/html")
            self.end_headers()
            self.wfile.write(WEB_UI_HTML.encode("utf-8"))
        else:
            self.send_error(404, "Page Not Found")

    def do_POST(self):
        if self.path == "/api/process":
            try:
                content_type = self.headers.get("Content-Type")
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length)

                # Simple multipart parsing
                boundary = content_type.split("boundary=")[1].encode("utf-8")
                parts = body.split(b"--" + boundary)
                
                file_bytes = None
                action = "visible"
                filename = "input.png"

                for part in parts:
                    if b'name="file"' in part:
                        header_end = part.find(b"\r\n\r\n")
                        if header_end != -1:
                            file_bytes = part[header_end + 4:-2]
                    elif b'name="action"' in part:
                        header_end = part.find(b"\r\n\r\n")
                        if header_end != -1:
                            action = part[header_end + 4:-2].decode("utf-8").strip()

                if not file_bytes:
                    self.send_error(400, "No file uploaded")
                    return

                with tempfile.TemporaryDirectory() as tmp_dir:
                    in_path = os.path.join(tmp_dir, filename)
                    out_path = os.path.join(tmp_dir, "output.png")

                    with open(in_path, "wb") as f:
                        f.write(file_bytes)

                    global REMOVER_ENGINE
                    if REMOVER_ENGINE is None:
                        REMOVER_ENGINE = WatermarkRemover(use_gpu=False)

                    if action == "metadata":
                        REMOVER_ENGINE.strip_metadata(in_path, out_path)
                    elif action == "invisible":
                        REMOVER_ENGINE.perturb_invisible(in_path, out_path)
                    else:
                        REMOVER_ENGINE.remove_visible(in_path, out_path, method="opencv")

                    with open(out_path, "rb") as f:
                        res_bytes = f.read()

                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(res_bytes)))
                    self.end_headers()
                    self.wfile.write(res_bytes)
            except Exception as e:
                self.send_error(500, f"Error processing file: {str(e)}")
        else:
            self.send_error(404, "Endpoint not found")

    def log_message(self, format, *args):
        pass  # Suppress default HTTP console logs


def start_browser_ui(port: int = 5000):
    """Starts local HTTP Web server and opens it in default web browser."""
    server_address = ("127.0.0.1", port)
    httpd = HTTPServer(server_address, WebUIRequestHandler)
    url = f"http://127.0.0.1:{port}"
    print(f"✓ AI-Watermark-Remover Web UI server listening at: {url}")
    print("  Opening browser...")
    webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
        httpd.server_close()
