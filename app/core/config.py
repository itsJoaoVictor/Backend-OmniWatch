import os
import time
from datetime import timezone, timedelta
from zoneinfo import ZoneInfo
from dotenv import load_dotenv

load_dotenv()

# Configuração do fuso horário padrão do servidor (Brasil - Horário de Brasília)
SERVER_TIMEZONE = "America/Sao_Paulo"
BRASILIA_TZ = timezone(timedelta(hours=-3))

os.environ["TZ"] = SERVER_TIMEZONE
if hasattr(time, "tzset"):
    time.tzset()

class Settings:
    DEBUG: bool = os.getenv("DEBUG", "True").lower() in ("true", "1", "t")
    SERVER_TIMEZONE: str = SERVER_TIMEZONE
    TMDB_API_KEY: str = os.getenv("TMDB_API_KEY", "")
    TMDB_BASE_URL: str = "https://api.themoviedb.org/3"
    
    @property
    def tz(self):
        try:
            return ZoneInfo(self.SERVER_TIMEZONE)
        except Exception:
            return BRASILIA_TZ
    
    # Fase 6: Embeddings Semânticos e LLM via OpenRouter / OpenAI API
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY", "")
    OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "deepseek/deepseek-v4.1-flash-1214")
    OPENAI_FALLBACK_MODELS: str = os.getenv(
        "OPENAI_FALLBACK_MODELS",
        "deepseek/deepseek-v4.1-flash-1214,z-ai/glm-5.3-flash",
    )
    OPENAI_MODEL_Embedding: str = os.getenv("OPENAI_MODEL_Embedding", "qwen/qwen3-embedding-8b")
    EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", "4096"))

    # 2º Estágio: Cross-Encoder Reranking via OpenRouter (/api/v1/rerank)
    RERANK_ENABLED: bool = os.getenv("RERANK_ENABLED", "True").lower() in ("true", "1", "t")
    OPENAI_MODEL_RERANK: str = os.getenv("OPENAI_MODEL_RERANK", "mongodb/rerank-3-lite")
    OPENAI_FALLBACK_RERANK_MODELS: str = os.getenv(
        "OPENAI_FALLBACK_RERANK_MODELS",
        "mongodb/rerank-3-lite,cohere/rerank-5-fast",
    )

    # 3º Estágio: Classificação editorial via OpenRouter Decisions (/api/v1/decisions)
    DECISIONS_ENABLED: bool = os.getenv("DECISIONS_ENABLED", "True").lower() in ("true", "1", "t")
    OPENAI_MODEL_DECISION: str = os.getenv("OPENAI_MODEL_DECISION", "typesafe/jev-1.16")
    OPENAI_FALLBACK_DECISION_MODELS: str = os.getenv(
        "OPENAI_FALLBACK_DECISION_MODELS",
        "typesafe/jev-1.16,liquid/d1.3,celeris/celeris-1.1-decision",
    )

    @property
    def decision_models(self) -> list[str]:
        """Retorna a cadeia ordenada e sem duplicatas de modelos para /decisions."""
        ordered: list[str] = []
        primary = (self.OPENAI_MODEL_DECISION or "").strip()
        if primary:
            ordered.append(primary)
        for raw in (self.OPENAI_FALLBACK_DECISION_MODELS or "").split(","):
            candidate = raw.strip()
            if candidate and candidate not in ordered:
                ordered.append(candidate)
        return ordered

    @property
    def llm_models(self) -> list[str]:
        """Retorna a cadeia ordenada e sem duplicatas de modelos LLM para fallback nativo no OpenRouter."""
        ordered: list[str] = []
        primary = (self.OPENAI_MODEL or "").strip()
        if primary:
            ordered.append(primary)
        for raw in (self.OPENAI_FALLBACK_MODELS or "").split(","):
            candidate = raw.strip()
            if candidate and candidate not in ordered:
                ordered.append(candidate)
        return ordered

    @property
    def rerank_models(self) -> list[str]:
        """Retorna a cadeia ordenada e sem duplicatas de modelos Cross-Encoder para /rerank."""
        ordered: list[str] = []
        primary = (self.OPENAI_MODEL_RERANK or "").strip()
        if primary:
            ordered.append(primary)
        for raw in (self.OPENAI_FALLBACK_RERANK_MODELS or "").split(","):
            candidate = raw.strip()
            if candidate and candidate not in ordered:
                ordered.append(candidate)
        return ordered

    # Sincronização de ocultos (Universos <-> Recomendações) e penalidade consciente de tier
    HIDDEN_SYNC_ENABLED: bool = os.getenv("HIDDEN_SYNC_ENABLED", "True").lower() in ("true", "1", "t")
    TIER_AWARE_PENALTY_ENABLED: bool = os.getenv("TIER_AWARE_PENALTY_ENABLED", "True").lower() in ("true", "1", "t")
    FORMAT_AVERSION_MIN_COUNT: int = int(os.getenv("FORMAT_AVERSION_MIN_COUNT", "3"))
    FORMAT_AVERSION_PENALTY: float = float(os.getenv("FORMAT_AVERSION_PENALTY", "8.0"))

settings = Settings()
