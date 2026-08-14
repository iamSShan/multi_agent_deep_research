"""
.env stores the values; Settings organizes, validates, and provides those values to your code.
"""

from functools import lru_cache

# BaseSettings automatically loads configuration values from
# environment variables and .env files.
#
# SettingsConfigDict lets us configure how BaseSettings
# should load and handle those values.
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Central application configuration.

    Keeping configuration here means the rest of the application
    doesn't need to read environment variables directly.
    """

    # Groq
    groq_api_key: str
    groq_model: str = "llama-3.3-70b-versatile"
    groq_fast_model: str = "llama-3.1-8b-instant"

    # PostgreSQL
    database_url: str = "postgresql://postgres:postgres@localhost:5432/research"

    # MCP
    mcp_server_url: str = "http://127.0.0.1:8001/mcp"

    # Research
    max_research_iterations: int = 3
    max_parallel_research_tasks: int = 8

    # FastAPI
    app_host: str = "127.0.0.1"
    app_port: int = 9000
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """
    Cached settings object.

    The same Settings object is reused throughout the application.
    It's used to cache the settings object, so your application doesn't repeatedly create a new Settings() object.
    """

    return Settings()
