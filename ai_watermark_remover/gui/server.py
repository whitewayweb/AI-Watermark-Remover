"""
AI Watermark Remover — Side-by-Side Interactive Canvas Editor & Neural Inpainting Server
Developed & Maintained by White Way Web.
"""

import os
import json
import base64
import io
import urllib.parse
import webbrowser
from http.server import HTTPServer, BaseHTTPRequestHandler
import numpy as np
import cv2
from PIL import Image
from ai_watermark_remover.api import WatermarkRemover

REMOVER_ENGINE = None
SAMPLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "examples", "sample_images")

SAMPLE_FILES = {
    "sora": {
        "path": os.path.join(SAMPLE_DIR, "sample_real_video_watermark.jpg"),
        "name": "sample_real_video_watermark.jpg",
        "mode": "visible",
        "title": "Real Video Watermark",
        "sub": "Corner Sora AI Badge"
    },
    "stock": {
        "path": os.path.join(SAMPLE_DIR, "real_watermark_africa-african-animal-cat-41315.jpeg"),
        "name": "real_watermark_animal.jpeg",
        "mode": "visible",
        "title": "Real Photo Watermark",
        "sub": "Forehead Text Watermark"
    },
    "c2pa": {
        "path": os.path.join(SAMPLE_DIR, "sample_dalle_portrait.png"),
        "name": "sample_dalle_c2pa.png",
        "mode": "metadata",
        "title": "Real DALL-E 3 C2PA",
        "sub": "106 C2PA Markers"
    }
}


def generate_sample_assets():
    """Ensures sample files are available."""
    os.makedirs(SAMPLE_DIR, exist_ok=True)
    return SAMPLE_FILES


UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Watermark Remover — White Way Web</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-main: #0b0f19;
            --bg-card: #151c2c;
            --bg-input: #0e1422;
            --primary: #38bdf8;
            --primary-hover: #0284c7;
            --accent: #f43f5e;
            --success: #10b981;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --border: #243048;
            --radius-lg: 16px;
            --radius-md: 10px;
        }

        * { box-sizing: border-box; margin: 0; padding: 0; }

        body {
            font-family: 'Inter', -apple-system, sans-serif;
            background-color: var(--bg-main);
            color: var(--text-main);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            padding: 24px;
        }

        .container { max-width: 1200px; width: 100%; }

        .navbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 20px;
            padding-bottom: 14px;
            border-bottom: 1px solid var(--border);
        }

        .brand { display: flex; align-items: center; gap: 12px; }

        .brand-logo {
            width: 38px;
            height: 38px;
            background: linear-gradient(135deg, #38bdf8, #0284c7);
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 800;
            font-size: 18px;
            color: #fff;
        }

        .brand-text h1 { font-size: 18px; font-weight: 700; color: #fff; }
        .brand-text p { font-size: 12px; color: var(--text-muted); }

        .badge-author {
            background-color: rgba(56, 189, 248, 0.1);
            color: var(--primary);
            border: 1px solid rgba(56, 189, 248, 0.3);
            padding: 4px 12px;
            border-radius: 16px;
            font-size: 12px;
            font-weight: 600;
        }

        .card {
            background-color: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: var(--radius-lg);
            padding: 24px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.5);
        }

        .section-title {
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.8px;
            color: var(--text-muted);
            margin-bottom: 12px;
        }

        /* SAMPLE GALLERY GRID */
        .sample-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 12px;
            margin-bottom: 16px;
        }

        .sample-item {
            background-color: var(--bg-input);
            border: 2px solid var(--border);
            border-radius: var(--radius-md);
            overflow: hidden;
            cursor: pointer;
            transition: all 0.2s ease;
        }

        .sample-item:hover, .sample-item.active {
            border-color: var(--primary);
            transform: translateY(-2px);
            box-shadow: 0 6px 16px rgba(56, 189, 248, 0.25);
        }

        .sample-thumb {
            width: 100%;
            height: 80px;
            object-fit: cover;
            display: block;
        }

        .sample-info {
            padding: 8px;
            text-align: center;
        }

        .sample-info h4 { font-size: 12px; font-weight: 600; color: #fff; }
        .sample-info p { font-size: 10px; color: var(--text-muted); }

        .upload-bar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            background-color: var(--bg-input);
            border: 1px solid var(--border);
            border-radius: var(--radius-md);
            padding: 10px 16px;
            margin-bottom: 20px;
        }

        .upload-title { font-size: 13px; font-weight: 600; color: #fff; }
        .upload-sub { font-size: 11px; color: var(--text-muted); }

        .btn-browse {
            background-color: #243048;
            color: #fff;
            padding: 8px 14px;
            border-radius: 6px;
            font-size: 12px;
            font-weight: 600;
            border: none;
            cursor: pointer;
        }

        /* SIDE-BY-SIDE MAIN VIEW */
        .workspace-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 20px;
        }

        .panel-box {
            background-color: #080c14;
            border: 1px solid var(--border);
            border-radius: var(--radius-md);
            padding: 16px;
            display: flex;
            flex-direction: column;
        }

        .panel-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 12px;
            padding-bottom: 10px;
            border-bottom: 1px solid var(--border);
        }

        .panel-title {
            font-size: 12px;
            font-weight: 700;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        .toolbar-group {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 11px;
            color: var(--text-muted);
        }

        .brush-slider {
            -webkit-appearance: none;
            width: 100px;
            height: 5px;
            background: #243048;
            border-radius: 3px;
            outline: none;
        }

        .brush-slider::-webkit-slider-thumb {
            -webkit-appearance: none;
            width: 14px;
            height: 14px;
            border-radius: 50%;
            background: var(--primary);
            cursor: pointer;
        }

        .btn-tool {
            background-color: var(--bg-input);
            border: 1px solid var(--border);
            color: #fff;
            padding: 5px 10px;
            border-radius: 6px;
            font-size: 11px;
            font-weight: 600;
            cursor: pointer;
        }

        .btn-tool:hover { background-color: #243048; }

        .canvas-wrapper {
            position: relative;
            width: 100%;
            flex: 1;
            min-height: 380px;
            background-color: #05080e;
            border-radius: 8px;
            display: flex;
            justify-content: center;
            align-items: center;
            overflow: hidden;
            cursor: crosshair;
        }

        #imageCanvas, #maskCanvas {
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            border-radius: 6px;
        }

        #maskCanvas {
            opacity: 0.75;
            pointer-events: auto;
        }

        .output-wrapper {
            position: relative;
            width: 100%;
            flex: 1;
            min-height: 380px;
            background-color: #05080e;
            border-radius: 8px;
            display: flex;
            justify-content: center;
            align-items: center;
            overflow: hidden;
        }

        .output-img {
            max-width: 100%;
            max-height: 440px;
            border-radius: 6px;
            display: none;
        }

        .empty-placeholder {
            color: var(--text-muted);
            font-size: 13px;
            text-align: center;
            line-height: 1.6;
        }

        .btn-process {
            width: 100%;
            padding: 16px;
            background: linear-gradient(135deg, var(--primary), #0284c7);
            color: #0b0f19;
            font-weight: 800;
            font-size: 15px;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            transition: all 0.2s ease;
        }

        .btn-process:hover { transform: translateY(-1px); }

        .btn-download {
            display: none;
            width: 100%;
            padding: 12px;
            margin-top: 12px;
            background-color: var(--success);
            color: #fff;
            text-align: center;
            border-radius: 8px;
            text-decoration: none;
            font-weight: 700;
            font-size: 13px;
        }

        .status-bar {
            margin-top: 14px;
            padding: 12px;
            background-color: var(--bg-input);
            border: 1px solid var(--border);
            border-radius: 8px;
            font-size: 13px;
            color: var(--primary);
            display: none;
            text-align: center;
        }

        .footer { margin-top: 24px; text-align: center; font-size: 12px; color: var(--text-muted); }
    </style>
</head>
<body>
    <div class="container">
        <div class="navbar">
            <div class="brand">
                <div class="brand-logo">W</div>
                <div class="brand-text">
                    <h1>AI Watermark Remover</h1>
                    <p>Side-by-Side Neural Inpainting Studio by White Way Web</p>
                </div>
            </div>
            <div class="badge-author">White Way Web</div>
        </div>

        <div class="card">
            <!-- SAMPLES GALLERY -->
            <div class="section-title">⚡ 1. Select Sample Media</div>
            <div class="sample-grid">
                <div class="sample-item active" id="sample-sora" onclick="selectSample('sora')">
                    <img class="sample-thumb" src="/api/sample-image?key=sora" alt="Real Video Frame">
                    <div class="sample-info">
                        <h4>Real Video Watermark</h4>
                        <p>Corner Sora AI Badge</p>
                    </div>
                </div>

                <div class="sample-item" id="sample-stock" onclick="selectSample('stock')">
                    <img class="sample-thumb" src="/api/sample-image?key=stock" alt="Real Photo Watermark">
                    <div class="sample-info">
                        <h4>Real Photo Watermark</h4>
                        <p>Forehead Text Watermark</p>
                    </div>
                </div>

                <div class="sample-item" id="sample-c2pa" onclick="selectSample('c2pa')">
                    <img class="sample-thumb" src="/api/sample-image?key=c2pa" alt="Real C2PA Asset">
                    <div class="sample-info">
                        <h4>Real DALL-E 3 C2PA</h4>
                        <p>106 C2PA Markers</p>
                    </div>
                </div>
            </div>

            <!-- UPLOAD BAR -->
            <div class="upload-bar">
                <div>
                    <div class="upload-title" id="selectedFileName">sample_real_video_watermark.jpg</div>
                    <div class="upload-sub" id="selectedFileSub">Paint over watermark on the left canvas, then click Inpaint</div>
                </div>
                <button class="btn-browse" onclick="document.getElementById('fileInput').click()">Browse Custom Image</button>
                <input type="file" id="fileInput" accept="image/*" onchange="handleFileSelect(event)" style="display:none">
            </div>

            <!-- SIDE-BY-SIDE WORKSPACE -->
            <div class="section-title">⚡ 2. Interactive Inpainting Workspace</div>
            <div class="workspace-grid">
                <!-- LEFT: INTERACTIVE BRUSH CANVAS -->
                <div class="panel-box">
                    <div class="panel-header">
                        <div class="panel-title">🖌️ Interactive Input (Draw Mask)</div>
                        <div class="toolbar-group">
                            <input type="range" id="brushSize" class="brush-slider" min="10" max="80" value="35">
                            <span id="brushSizeVal">35px</span>
                            <button type="button" class="btn-tool" onclick="resetCanvasMask()">🧹 Clear</button>
                            <button type="button" class="btn-tool" onclick="autoFillPresetMask()">✨ Auto Mask</button>
                        </div>
                    </div>
                    <div class="canvas-wrapper" id="canvasContainer">
                        <canvas id="imageCanvas"></canvas>
                        <canvas id="maskCanvas"></canvas>
                    </div>
                </div>

                <!-- RIGHT: LIVE CLEANED OUTPUT -->
                <div class="panel-box">
                    <div class="panel-header">
                        <div class="panel-title">✨ LaMA Cleaned Output</div>
                        <span style="font-size: 11px; color: var(--success); font-weight: 700;">Deep Neural Network</span>
                    </div>
                    <div class="output-wrapper" id="outputContainer">
                        <div class="empty-placeholder" id="outputPlaceholder">
                            👈 Paint red strokes over watermark<br>then click <strong>Inpaint & Remove Watermark</strong>
                        </div>
                        <img id="resOutput" class="output-img" alt="Cleaned Output">
                    </div>
                    <a id="downloadBtn" class="btn-download" download="cleaned_image.png">⬇️ Download Cleaned Image</a>
                </div>
            </div>

            <!-- ACTION BUTTON -->
            <form id="processForm">
                <button type="submit" class="btn-process">⚡ Inpaint & Remove Watermark with LaMA AI</button>
            </form>

            <div class="status-bar" id="statusBar">Running LaMA Deep Neural Network Inpainting...</div>
        </div>

        <div class="footer">Developed & Maintained by <strong>White Way Web</strong> — Open Source under MIT License</div>
    </div>

    <script>
        let currentSampleKey = "sora";
        let customFileBase64 = null;
        let isDrawing = false;
        let brushSize = 35;
        let loadedImg = new Image();

        const imageCanvas = document.getElementById('imageCanvas');
        const maskCanvas = document.getElementById('maskCanvas');
        const imgCtx = imageCanvas.getContext('2d');
        const maskCtx = maskCanvas.getContext('2d');
        const container = document.getElementById('canvasContainer');

        document.getElementById('brushSize').addEventListener('input', function(e) {
            brushSize = parseInt(e.target.value);
            document.getElementById('brushSizeVal').innerText = brushSize + "px";
        });

        function setupCanvasDrawing() {
            maskCanvas.addEventListener('mousedown', startDrawing);
            maskCanvas.addEventListener('mousemove', draw);
            maskCanvas.addEventListener('mouseup', stopDrawing);
            maskCanvas.addEventListener('mouseleave', stopDrawing);

            maskCanvas.addEventListener('touchstart', (e) => {
                const touch = e.touches[0];
                const rect = maskCanvas.getBoundingClientRect();
                isDrawing = true;
                drawPixel(touch.clientX - rect.left, touch.clientY - rect.top);
                e.preventDefault();
            });

            maskCanvas.addEventListener('touchmove', (e) => {
                if (!isDrawing) return;
                const touch = e.touches[0];
                const rect = maskCanvas.getBoundingClientRect();
                drawPixel(touch.clientX - rect.left, touch.clientY - rect.top);
                e.preventDefault();
            });

            maskCanvas.addEventListener('touchend', stopDrawing);
        }

        function startDrawing(e) {
            isDrawing = true;
            const rect = maskCanvas.getBoundingClientRect();
            drawPixel(e.clientX - rect.left, e.clientY - rect.top);
        }

        function draw(e) {
            if (!isDrawing) return;
            const rect = maskCanvas.getBoundingClientRect();
            drawPixel(e.clientX - rect.left, e.clientY - rect.top);
        }

        function stopDrawing() {
            isDrawing = false;
            maskCtx.beginPath();
        }

        function drawPixel(x, y) {
            maskCtx.fillStyle = "rgba(244, 63, 94, 0.85)";
            maskCtx.beginPath();
            maskCtx.arc(x, y, brushSize / 2, 0, Math.PI * 2);
            maskCtx.fill();
        }

        function loadCanvasImage(src, onLoaded) {
            loadedImg = new Image();
            loadedImg.crossOrigin = "anonymous";
            loadedImg.onload = function() {
                const maxW = Math.min(container.clientWidth || 500, 520);
                const maxH = 400;
                const scale = Math.min(maxW / loadedImg.width, maxH / loadedImg.height, 1.0);
                const displayW = Math.round(loadedImg.width * scale);
                const displayH = Math.round(loadedImg.height * scale);

                container.style.height = displayH + "px";
                document.getElementById('outputContainer').style.height = displayH + "px";

                imageCanvas.width = displayW;
                imageCanvas.height = displayH;
                maskCanvas.width = displayW;
                maskCanvas.height = displayH;

                imgCtx.clearRect(0, 0, displayW, displayH);
                imgCtx.drawImage(loadedImg, 0, 0, displayW, displayH);

                maskCtx.clearRect(0, 0, displayW, displayH);

                if (onLoaded) onLoaded(displayW, displayH);
            };
            loadedImg.src = src;
        }

        function resetCanvasMask() {
            maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
        }

        function autoFillPresetMask() {
            resetCanvasMask();
            maskCtx.fillStyle = "rgba(244, 63, 94, 0.85)";
            const w = maskCanvas.width;
            const h = maskCanvas.height;

            if (currentSampleKey === "sora") {
                maskCtx.fillRect(w * 0.03, h * 0.03, w * 0.32, h * 0.10);
            } else if (currentSampleKey === "stock") {
                maskCtx.fillRect(w * 0.05, h * 0.12, w * 0.90, h * 0.36);
            }
        }

        function selectSample(key) {
            currentSampleKey = key;
            customFileBase64 = null;

            document.querySelectorAll('.sample-item').forEach(el => el.classList.remove('active'));
            document.getElementById('sample-' + key).classList.add('active');

            const names = {
                'sora': 'sample_real_video_watermark.jpg',
                'stock': 'real_watermark_animal.jpeg',
                'c2pa': 'sample_dalle_c2pa.png'
            };

            document.getElementById('selectedFileName').innerText = names[key];
            document.getElementById('selectedFileSub').innerText = "Paint over watermark on the left canvas, then click Inpaint";

            document.getElementById('outputPlaceholder').style.display = 'block';
            document.getElementById('resOutput').style.display = 'none';
            document.getElementById('downloadBtn').style.display = 'none';

            loadCanvasImage("/api/sample-image?key=" + key, () => {
                if (key !== "c2pa") {
                    autoFillPresetMask();
                }
            });
        }

        function handleFileSelect(event) {
            if (event.target.files.length) {
                const file = event.target.files[0];
                const reader = new FileReader();
                reader.onload = function(e) {
                    customFileBase64 = e.target.result;
                    currentSampleKey = null;
                    document.querySelectorAll('.sample-item').forEach(el => el.classList.remove('active'));

                    document.getElementById('selectedFileName').innerText = file.name;
                    document.getElementById('selectedFileSub').innerText = (file.size / 1024).toFixed(1) + " KB — User uploaded custom image";

                    document.getElementById('outputPlaceholder').style.display = 'block';
                    document.getElementById('resOutput').style.display = 'none';
                    document.getElementById('downloadBtn').style.display = 'none';

                    loadCanvasImage(customFileBase64, null);
                };
                reader.readAsDataURL(file);
            }
        }

        function getHighResMaskBase64() {
            const offscreen = document.createElement('canvas');
            offscreen.width = loadedImg.width;
            offscreen.height = loadedImg.height;
            const offCtx = offscreen.getContext('2d');

            offCtx.fillStyle = "#000000";
            offCtx.fillRect(0, 0, offscreen.width, offscreen.height);

            const tempCanvas = document.createElement('canvas');
            tempCanvas.width = maskCanvas.width;
            tempCanvas.height = maskCanvas.height;
            const tempCtx = tempCanvas.getContext('2d');
            tempCtx.drawImage(maskCanvas, 0, 0);

            const imgData = tempCtx.getImageData(0, 0, maskCanvas.width, maskCanvas.height);
            for (let i = 0; i < imgData.data.length; i += 4) {
                if (imgData.data[i + 3] > 10) {
                    imgData.data[i] = 255;
                    imgData.data[i + 1] = 255;
                    imgData.data[i + 2] = 255;
                    imgData.data[i + 3] = 255;
                }
            }
            tempCtx.putImageData(imgData, 0, 0);

            offCtx.drawImage(tempCanvas, 0, 0, offscreen.width, offscreen.height);
            return offscreen.toDataURL('image/png');
        }

        document.getElementById('processForm').addEventListener('submit', async function(e) {
            e.preventDefault();
            const statusBar = document.getElementById('statusBar');

            statusBar.style.display = 'block';
            statusBar.innerText = "Running LaMA Deep Neural Network Inpainting...";

            try {
                const maskBase64 = getHighResMaskBase64();
                const payload = {
                    sample_key: currentSampleKey,
                    file_base64: customFileBase64,
                    mask_base64: maskBase64,
                    action: (currentSampleKey === "c2pa") ? "metadata" : "visible"
                };

                const response = await fetch('/api/process-json', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });

                const data = await response.json();
                if (!data.success) throw new Error(data.error || "Inpainting failed");

                document.getElementById('outputPlaceholder').style.display = 'none';
                const outputImg = document.getElementById('resOutput');
                outputImg.src = data.image_base64;
                outputImg.style.display = 'block';

                const downloadBtn = document.getElementById('downloadBtn');
                downloadBtn.href = data.image_base64;
                downloadBtn.style.display = 'block';

                statusBar.style.display = 'none';
            } catch (err) {
                statusBar.style.display = 'block';
                statusBar.innerText = "Error: " + err.message;
            }
        });

        setupCanvasDrawing();
        selectSample('sora');
    </script>
</body>
</html>
"""


class WebUIRequestHandler(BaseHTTPRequestHandler):
    """HTTP Handler serving Web UI and JSON inpainting APIs."""

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-type", "text/html")
            self.end_headers()
            self.wfile.write(UI_HTML.encode("utf-8"))

        elif parsed.path == "/api/sample-image":
            query = urllib.parse.parse_qs(parsed.query)
            key = query.get("key", ["sora"])[0]
            generate_sample_assets()
            sample_info = SAMPLE_FILES.get(key, SAMPLE_FILES["sora"])

            with open(sample_info["path"], "rb") as f:
                img_bytes = f.read()

            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(img_bytes)))
            self.end_headers()
            self.wfile.write(img_bytes)
        else:
            self.send_error(404, "Page Not Found")

    def do_POST(self):
        if self.path == "/api/process-json":
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length)
                payload = json.loads(body.decode("utf-8"))

                sample_key = payload.get("sample_key")
                file_base64 = payload.get("file_base64")
                mask_base64 = payload.get("mask_base64")
                action = payload.get("action", "visible")

                generate_sample_assets()

                # 1. Load input image
                if file_base64:
                    raw_data = base64.b64decode(file_base64.split(",")[-1])
                    img_pil = Image.open(io.BytesIO(raw_data)).convert("RGB")
                    img_np = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
                else:
                    sample_info = SAMPLE_FILES.get(sample_key, SAMPLE_FILES["sora"])
                    img_np = cv2.imread(sample_info["path"])

                global REMOVER_ENGINE
                if REMOVER_ENGINE is None:
                    REMOVER_ENGINE = WatermarkRemover(use_gpu=False)

                # 2. Run action
                if action == "metadata":
                    # Scrub metadata from memory buffer
                    img_clean = Image.fromarray(cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB))
                    out_buf = io.BytesIO()
                    img_clean.save(out_buf, format="PNG")
                    res_base64 = "data:image/png;base64," + base64.b64encode(out_buf.getvalue()).decode()
                else:
                    # 3. Decode mask
                    raw_mask = base64.b64decode(mask_base64.split(",")[-1])
                    mask_pil = Image.open(io.BytesIO(raw_mask)).convert("L")
                    mask_np = np.array(mask_pil)

                    # Ensure mask size matches image size exactly
                    if mask_np.shape[:2] != img_np.shape[:2]:
                        mask_np = cv2.resize(mask_np, (img_np.shape[1], img_np.shape[0]), interpolation=cv2.INTER_NEAREST)

                    # Run LaMA Neural Network
                    res_np = REMOVER_ENGINE.visible_engine.inpaint_lama(img_np, mask_np)
                    res_pil = Image.fromarray(cv2.cvtColor(res_np, cv2.COLOR_BGR2RGB))

                    out_buf = io.BytesIO()
                    res_pil.save(out_buf, format="PNG")
                    res_base64 = "data:image/png;base64," + base64.b64encode(out_buf.getvalue()).decode()

                response_data = json.dumps({"success": True, "image_base64": res_base64})

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response_data)))
                self.end_headers()
                self.wfile.write(response_data.encode("utf-8"))
            except Exception as e:
                import traceback
                traceback.print_exc()
                err_data = json.dumps({"success": False, "error": str(e)})
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_data)))
                self.end_headers()
                self.wfile.write(err_data.encode("utf-8"))
        else:
            self.send_error(404, "Endpoint not found")

    def log_message(self, format, *args):
        pass


class ReusableHTTPServer(HTTPServer):
    allow_reuse_address = True


def start_browser_ui(port: int = 8080):
    """Starts local HTTP Web server and opens default web browser."""
    generate_sample_assets()
    server_address = ("127.0.0.1", port)
    try:
        httpd = ReusableHTTPServer(server_address, WebUIRequestHandler)
    except OSError:
        port = port + 1
        server_address = ("127.0.0.1", port)
        httpd = ReusableHTTPServer(server_address, WebUIRequestHandler)
    url = f"http://127.0.0.1:{port}"
    print(f"✓ AI-Watermark-Remover Web UI server listening at: {url}")
    print("  Opening browser...")
    webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
        httpd.server_close()
