"""Application configuration using Pydantic Settings."""

from pathlib import Path
from typing import Literal
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # Database
    DATABASE_URL: str = "postgresql+asyncpg://postgres:password@localhost:5432/taiwan_lottery"
    DATABASE_URL_SYNC: str = "postgresql+psycopg2://postgres:password@localhost:5432/taiwan_lottery"

    # App
    APP_NAME: str = "AI 數字盤面分析系統"
    APP_ENV: str = "development"
    DEBUG: bool = True
    SECRET_KEY: str = "change-me"

    # ML
    MODEL_ARTIFACTS_DIR: Path = Path("./model_artifacts")
    TORCH_DEVICE: str = "cpu"

    LAYOUT_OCR_BACKEND: Literal["ollama", "legacy"] = "ollama"
    OLLAMA_BASE_URL: str = "http://127.0.0.1:11434"
    OLLAMA_MODEL: str = "qwen3-vl:4b-instruct"
    OLLAMA_TIMEOUT_SECONDS: float = Field(default=240, gt=0, le=1800)

    OLLAMA_NUM_CTX: int | None = Field(default=None, ge=1024, le=32768)
    OLLAMA_NUM_BATCH: int | None = Field(default=None, ge=1, le=2048)
    OLLAMA_NUM_THREAD: int | None = Field(default=None, ge=1, le=128)
    OLLAMA_NUM_GPU: int | None = Field(default=None, ge=0, le=256)
    OLLAMA_OCR_LONG_EDGE: int | None = None

    # Scraper
    SCRAPER_ENABLED: bool = True
    BINGO_SCRAPE_URL: str = "https://www.taiwanlottery.com/lotto/bingobingo/history.aspx"


    @field_validator("OLLAMA_OCR_LONG_EDGE")
    @classmethod
    def valid_ocr_resolution(cls, value):
        if value not in (None,640,960,1280,1600):
            raise ValueError("OCR long edge must be 640, 960, 1280 or 1600")
        return value


settings = Settings()
