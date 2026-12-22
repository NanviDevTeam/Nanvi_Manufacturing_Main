import os
os.environ["ORT_DISABLE_CPU_ARENA"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ONNXRUNTIME_DISABLE_GPU"] = "1"
os.environ["ORT_LOG_LEVEL"] = "3"
os.environ["ORT_LOGGING_LEVEL"] = "3"
os.environ["OMP_NUM_THREADS"] = "1"

from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, PlainTextResponse
from app.db import init_db
from app.modules.drawing_to_3d.routes import router as d3_router
from app.modules.metrology.routes import router as metrology_router
from app.modules.quotations.routes import router as quotations_v2_router
from app.assistant.routes import router as assistant_router, store as assistant_store
from app.assistant import llm as assistant_llm
from app.modules.drawing_to_3d.yolo_client import default_client as yolo_client
from inspection.api import router as inspection_router

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="Nanvi Manufacturing AI - Drawing to 3D CAD & Multi-Agent Intelligence", version="2.0.0")

# Configure CORS safely:
# - If CORS_ORIGINS is set (comma-separated URLs), allow those origins explicitly.
# - On Render/Railway with CORS_ORIGINS unset, default to strict same-origin ([]).
# - Locally with CORS_ORIGINS unset, allow localhost dev origins.
_raw_cors = os.getenv("CORS_ORIGINS", "").strip()
_is_cloud = bool(os.getenv("RENDER") or os.getenv("RAILWAY_ENVIRONMENT") or os.getenv("RAILWAY_PROJECT_ID"))
if _raw_cors:
    _cors_origins = [o.strip() for o in _raw_cors.split(",") if o.strip()]
    _cors_allow_creds = "*" not in _cors_origins
elif _is_cloud:
    _cors_origins = []
    _cors_allow_creds = False
else:
    _cors_origins = ["http://localhost:8000", "http://127.0.0.1:8000"]
    _cors_allow_creds = True

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_allow_creds,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _static_cache_headers(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    if response.status_code in (200, 206):
        if path.startswith("/static/media/") or path.startswith("/static/vendor/") or path.endswith((".mp4", ".jpg", ".png", ".webp")):
            response.headers.setdefault("Cache-Control", "public, max-age=86400")
        elif path.startswith("/static/") and path.endswith((".css", ".js")):
            response.headers["Cache-Control"] = "no-cache, must-revalidate"
        elif path in ("/", "/login", "/dashboard", "/platform", "/capabilities", "/about", "/contact", "/industries", "/workflow", "/precision"):
            response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response


def _ensure_runtime_dirs() -> None:
    """Ensure writable data subdirectories exist (critical when Render mounts an empty disk at /app/data)."""
    from app.db import DATA_DIR
    for sub in ("uploads", "outputs", "quotations", "feedback"):
        (DATA_DIR / sub).mkdir(parents=True, exist_ok=True)
    fb_override = os.getenv("FEEDBACK_DIR", "").strip()
    if fb_override:
        Path(fb_override).mkdir(parents=True, exist_ok=True)


_ensure_runtime_dirs()
init_db()
app.include_router(d3_router)
app.include_router(metrology_router)
app.include_router(quotations_v2_router)
app.include_router(assistant_router)
app.include_router(inspection_router)


@app.api_route("/api/health", methods=["GET", "HEAD"])
def health():
    yolo_mode = "huggingface-gpu" if yolo_client.is_configured() else "local-opencv"
    return {
        "status": "ok",
        "ok": True,
        "assistant": "Nanvi AI Assistant",
        "ai": "groq" if assistant_llm.enabled() else "deterministic",
        "mode_label": "AI-assisted" if assistant_llm.enabled() else "Deterministic extraction",
        "database": "supabase" if assistant_store.sb else "sqlite",
        "yolo_inference": yolo_mode,
        "yolo_remote_configured": yolo_client.is_configured(),
    }


@app.api_route("/robots.txt", methods=["GET", "HEAD"])
def robots():
    return PlainTextResponse("User-agent: *\nDisallow:\n")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.api_route("/", methods=["GET", "HEAD"])
def index():
    return FileResponse(STATIC / "index.html")


@app.api_route("/platform", methods=["GET", "HEAD"], include_in_schema=False)
def page_platform():
    return FileResponse(STATIC / "index.html")


@app.api_route("/capabilities", methods=["GET", "HEAD"], include_in_schema=False)
def page_capabilities():
    return FileResponse(STATIC / "index.html")


@app.api_route("/about", methods=["GET", "HEAD"], include_in_schema=False)
def page_about():
    return FileResponse(STATIC / "index.html")


@app.api_route("/contact", methods=["GET", "HEAD"], include_in_schema=False)
def page_contact():
    return FileResponse(STATIC / "index.html")


@app.api_route("/industries", methods=["GET", "HEAD"], include_in_schema=False)
def page_industries():
    return FileResponse(STATIC / "index.html")


@app.api_route("/workflow", methods=["GET", "HEAD"], include_in_schema=False)
def page_workflow():
    return FileResponse(STATIC / "index.html")


@app.api_route("/precision", methods=["GET", "HEAD"], include_in_schema=False)
def page_precision():
    return FileResponse(STATIC / "index.html")


@app.api_route("/login", methods=["GET", "HEAD"], include_in_schema=False)
def page_login():
    return FileResponse(STATIC / "index.html")


@app.api_route("/dashboard", methods=["GET", "HEAD"], include_in_schema=False)
def page_dashboard():
    return FileResponse(STATIC / "index.html")



