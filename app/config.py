import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY", ""))
    base_url: str = field(default_factory=lambda: os.getenv(
        "LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"))
    # Comma-separated: the first model is used; the next ones are fallbacks when a model is overloaded (503) or retired (404).
    chat_model: str = field(default_factory=lambda: os.getenv("CHAT_MODEL", "gemini-3.5-flash,gemini-flash-latest"))
    embed_model: str = field(default_factory=lambda: os.getenv("EMBED_MODEL", "gemini-embedding-001"))
    embed_dims: int = int(os.getenv("EMBED_DIMS", "768"))
    # Serverless hosts (Vercel) only allow writes under /tmp.
    data_dir: Path = field(default_factory=lambda: Path(os.getenv(
        "DATA_DIR", "/tmp/fma-data" if os.getenv("VERCEL") else ROOT / "data")))
    # Embedding cache committed to the repo: vectors keyed by a hash of each chunk's text.
    # Only new or changed doc sections are re-embedded, so restarts cost ~0 API calls.
    cache_dir: Path = ROOT / "index"
    sources_file: Path = ROOT / "sources.txt"
    top_k: int = int(os.getenv("TOP_K", "6"))
    # Below this cosine score the question is treated as out of scope and the LLM is not called.
    # Calibrated on evals/: in-scope questions scored >= 0.69, off-topic ones ~0.48.
    min_score: float = float(os.getenv("MIN_SCORE", "0.6"))
    rate_per_minute: int = int(os.getenv("RATE_PER_MINUTE", "6"))   # per IP
    daily_cap: int = int(os.getenv("DAILY_CAP", "400"))              # all users, protects free quota
    max_question_chars: int = 500


settings = Settings()
