"""EEDepth Web Server - Enhanced-Edge Underwater Depth Estimation."""

import io
import logging
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from app.depth_model import get_estimator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="EEDepth - Underwater Depth Estimation")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files for sample images
STATIC_DIR = Path(__file__).parent.parent / "static"
SAMPLE_DIR = Path(__file__).parent.parent / "sample_images"
STATIC_DIR.mkdir(exist_ok=True)
SAMPLE_DIR.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/samples", StaticFiles(directory=str(SAMPLE_DIR)), name="samples")


@app.on_event("startup")
async def startup_event():
    """Pre-load the depth estimation model on startup."""
    logger.info("Loading depth estimation model...")
    get_estimator()
    logger.info("Model loaded successfully.")


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the main HTML page."""
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text())


@app.get("/api/samples")
async def list_samples():
    """List available sample underwater images."""
    samples = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        for f in SAMPLE_DIR.glob(ext):
            samples.append({"name": f.stem, "url": f"/samples/{f.name}"})
    return JSONResponse(content=samples)


@app.post("/api/depth")
async def estimate_depth(file: UploadFile = File(...)):
    """Estimate depth from an uploaded image.

    Returns the depth map as a PNG image.
    """
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    estimator = get_estimator()
    depth_map = estimator.estimate_depth(image)

    buf = io.BytesIO()
    depth_map.save(buf, format="PNG")
    buf.seek(0)

    return Response(content=buf.getvalue(), media_type="image/png")
