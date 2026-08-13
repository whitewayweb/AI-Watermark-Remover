"""
PyWebview GUI Launcher and JS API bridge.
"""

import os
from typing import Dict, Any
from ai_watermark_remover.api import WatermarkRemover


class ApiBridge:
    """JS Bridge exposed to PyWebview frontend."""

    def __init__(self):
        self.remover = WatermarkRemover()

    def process_file(self, input_path: str, output_path: str, action: str) -> Dict[str, Any]:
        try:
            if action == "visible":
                res = self.remover.remove_visible(input_path, output_path)
            elif action == "metadata":
                res = self.remover.strip_metadata(input_path, output_path)
            elif action == "invisible":
                res = self.remover.perturb_invisible(input_path, output_path)
            elif action == "video":
                res = self.remover.process_video(input_path, output_path)
            else:
                return {"status": "error", "message": f"Unknown action: {action}"}
            return {"status": "success", "output_path": res}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def inspect_file(self, input_path: str) -> Dict[str, Any]:
        try:
            data = self.remover.inspect(input_path)
            return {"status": "success", "data": data}
        except Exception as e:
            return {"status": "error", "message": str(e)}


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Watermark Remover - White Way Web</title>
    <style>
        :root {
            --bg-color: #0f172a;
            --card-bg: #1e293b;
            --accent: #38bdf8;
            --accent-hover: #0284c7;
            --text-color: #f8fafc;
            --text-muted: #94a3b8;
            --border-color: #334155;
        }
        body {
            margin: 0;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: var(--bg-color);
            color: var(--text-color);
            padding: 24px;
            display: flex;
            flex-direction: column;
            align-items: center;
        }
        .container {
            max-width: 680px;
            width: 100%;
        }
        .header {
            text-align: center;
            margin-bottom: 28px;
        }
        .header h1 {
            font-size: 24px;
            font-weight: 700;
            margin: 0 0 8px 0;
            color: var(--text-color);
        }
        .header p {
            color: var(--text-muted);
            font-size: 14px;
            margin: 0;
        }
        .card {
            background-color: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 24px;
            box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
        }
        .form-group {
            margin-bottom: 18px;
        }
        label {
            display: block;
            font-size: 13px;
            font-weight: 600;
            margin-bottom: 6px;
            color: var(--text-muted);
        }
        input[type="text"], select {
            width: 100%;
            padding: 10px 14px;
            border-radius: 8px;
            border: 1px solid var(--border-color);
            background-color: #0f172a;
            color: #fff;
            font-size: 14px;
            box-sizing: border-box;
        }
        button {
            width: 100%;
            padding: 12px;
            background-color: var(--accent);
            color: #0f172a;
            font-weight: 700;
            font-size: 14px;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            transition: background 0.2s ease;
        }
        button:hover {
            background-color: var(--accent-hover);
        }
        #status-log {
            margin-top: 18px;
            padding: 12px;
            border-radius: 8px;
            background-color: #0f172a;
            border: 1px solid var(--border-color);
            font-family: monospace;
            font-size: 12px;
            min-height: 48px;
            color: var(--accent);
        }
        .footer {
            margin-top: 24px;
            text-align: center;
            font-size: 12px;
            color: var(--text-muted);
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>AI Watermark Remover</h1>
            <p>Open-source media processing library by White Way Web</p>
        </div>
        <div class="card">
            <div class="form-group">
                <label>Input File Path</label>
                <input type="text" id="inputPath" placeholder="/path/to/input.png">
            </div>
            <div class="form-group">
                <label>Output File Path</label>
                <input type="text" id="outputPath" placeholder="/path/to/output.png">
            </div>
            <div class="form-group">
                <label>Action Mode</label>
                <select id="actionMode">
                    <option value="visible">Remove Visible Watermark (Florence-2 + LaMA)</option>
                    <option value="metadata">Strip Provenance Metadata (C2PA / EXIF)</option>
                    <option value="invisible">Perturb Invisible Watermark (SynthID / FFT)</option>
                    <option value="video">Process Video File (Frame Inpaint + Audio Preservation)</option>
                </select>
            </div>
            <button onclick="runProcess()">Start Processing</button>
            <div id="status-log">Ready. Select file and action mode to process.</div>
        </div>
        <div class="footer">
            Developed & Maintained by <strong>White Way Web</strong>
        </div>
    </div>
    <script>
        function runProcess() {
            const input = document.getElementById('inputPath').value.trim();
            const output = document.getElementById('outputPath').value.trim();
            const action = document.getElementById('actionMode').value;
            const log = document.getElementById('status-log');

            if (!input || !output) {
                log.innerText = "Error: Please specify both input and output file paths.";
                return;
            }

            log.innerText = "Processing media file...";
            if (window.pywebview && window.pywebview.api) {
                window.pywebview.api.process_file(input, output, action).then(res => {
                    if (res.status === "success") {
                        log.innerText = "Success! Output saved to: " + res.output_path;
                    } else {
                        log.innerText = "Error: " + res.message;
                    }
                });
            } else {
                log.innerText = "Webview API initialized in standalone browser mode.";
            }
        }
    </script>
</body>
</html>
"""


def start_gui():
    """Launches PyWebview window."""
    try:
        import webview
        bridge = ApiBridge()
        window = webview.create_window(
            title="AI Watermark Remover - White Way Web",
            html=HTML_TEMPLATE,
            js_api=bridge,
            width=750,
            height=600
        )
        webview.start()
    except ImportError:
        print("pywebview is not installed. Install with: pip install 'ai-watermark-remover[gui]'")
