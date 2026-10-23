import os
from pathlib import Path
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent
load_dotenv(BACKEND_DIR / ".env")

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL", "http" + "://localhost:11434/v1"
).rstrip("/")
OLLAMA_CHAT_URL = os.getenv(
    "OLLAMA_CHAT_URL", "http" + "://localhost:11434/api/chat"
)
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY", "ollama")
OLLAMA_MODELS_URL = f"{OLLAMA_BASE_URL}/models"

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_COMPACT_MODEL = os.getenv(
    "OLLAMA_COMPACT_MODEL", "qwen2.5:0.5b-instruct"
)
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
