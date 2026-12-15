"""Central configuration for Nanvi AI Assistant (13-Agent LangGraph Orchestrator)."""
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent.parent
# Load .env from project root or parent workspace root if available
for env_candidate in (ROOT / ".env", ROOT.parent / ".env"):
    if env_candidate.exists():
        load_dotenv(env_candidate, override=False)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto").strip().lower()

# Central model registry: change models here / in .env, never inside agent files.
MODELS = {
    "fast": os.getenv("MODEL_FAST", "openai/gpt-oss-20b"),
    "strong": os.getenv("MODEL_STRONG", "openai/gpt-oss-120b"),
    "chat": os.getenv("MODEL_CHAT", "openai/gpt-oss-120b"),
    "vision": os.getenv("MODEL_VISION", "meta-llama/llama-4-scout-17b-16e-instruct"),
}
GEMINI_MODELS = {
    "fast": os.getenv("GEMINI_MODEL_ASSISTANT_FAST", os.getenv("GEMINI_MODEL_DEFAULT", "gemini-3.5-flash-lite")),
    "strong": os.getenv("GEMINI_MODEL_ASSISTANT_STRONG", os.getenv("GEMINI_MODEL_DEFAULT", "gemini-3.5-flash-lite")),
    "chat": os.getenv("GEMINI_MODEL_ASSISTANT_CHAT", os.getenv("GEMINI_MODEL_DEFAULT", "gemini-3.5-flash-lite")),
    "vision": os.getenv("GEMINI_MODEL_ASSISTANT_VISION", os.getenv("GEMINI_MODEL_DEFAULT", "gemini-3.5-flash-lite")),
}
MODEL_FALLBACK = os.getenv("MODEL_FALLBACK", "openai/gpt-oss-20b")

SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_KEY = (os.getenv("SUPABASE_KEY", "") or os.getenv("SUPABASE_SERVICE_KEY", "")).strip()

DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DATA_FILE = DATA_DIR / "store.json"
DB_FILE = DATA_DIR / "store.sqlite3"
REFERENCE_PACK_DIR = DATA_DIR / "engineering_drawing_intelligence_reference_pack"
QUOTATION_DIR = DATA_DIR / "quotations"
FRONTEND_DIR = ROOT / "app" / "static"
