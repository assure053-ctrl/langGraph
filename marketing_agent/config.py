from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # Meta (Facebook / Instagram)
    META_APP_ID: str = ""
    META_APP_SECRET: str = ""
    META_ACCESS_TOKEN: str = ""          # Page Access Token
    META_PAGE_ID: str = ""               # Facebook Page ID
    META_IG_ACCOUNT_ID: str = ""         # Instagram Business Account ID

    # X (Twitter) API v2
    X_API_KEY: str = ""
    X_API_SECRET: str = ""
    X_ACCESS_TOKEN: str = ""
    X_ACCESS_TOKEN_SECRET: str = ""
    X_BEARER_TOKEN: str = ""

    # App
    SECRET_KEY: str = "change-me-in-production"
    DEBUG: bool = True

    class Config:
        env_file = ".env"
        extra = "ignore"


@lru_cache
def get_settings() -> Settings:
    return Settings()
