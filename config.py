"""Central configuration for the support chatbot (no secrets, no API keys)."""
from __future__ import annotations

from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent
DB_PATH: Path = BASE_DIR / "chatbot.db"

# NLTK: data is stored locally. Set NLTK_AUTO_DOWNLOAD = False for a strictly
# no-network run; built-in fallbacks are used when NLTK data is missing.
NLTK_DATA_DIR: Path = BASE_DIR / "nltk_data"
NLTK_AUTO_DOWNLOAD: bool = False

# Branding values substituted into FAQ answers ({company}, {email}, {phone}).
COMPANY_NAME: str = "Acme Store"
SUPPORT_EMAIL: str = "support@acme.example"
SUPPORT_PHONE: str = "+1-555-0100"

# Matching thresholds (cosine-similarity based).
CONFIDENCE_LOW: float = 0.25    # below this -> fallback answer
CONFIDENCE_HIGH: float = 0.45   # between LOW and HIGH -> hedged answer
FOLLOWUP_STANDALONE_SCORE: float = 0.60  # strong standalone match = not a follow-up
TOPIC_BOOST: float = 0.05       # tie-breaker bonus for the active topic

# Conversation context.
CONTEXT_TURNS: int = 4
SESSION_TTL_SECONDS: int = 30 * 60
MAX_SESSIONS: int = 5000

# API limits.
MAX_MESSAGE_LENGTH: int = 500
MAX_LOG_PAGE_SIZE: int = 200

# Server.
HOST: str = "127.0.0.1"
PORT: int = 8000
