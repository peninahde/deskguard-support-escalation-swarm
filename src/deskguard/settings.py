"""Settings from the environment and the (git-ignored) .env file. Real environment variables win over .env."""

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash-1214"
DEFAULT_MAX_CALLS = 60


def read_env_file(path: Path = Path(".env")) -> dict[str, str]:
    values: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                name, value = line.split("=", 1)
                values[name.strip()] = value.strip().strip('"').strip("'")
    return values


@dataclass(frozen=True)
class Settings:
    openrouter_api_key: str
    model: str
    langfuse_public_key: str
    langfuse_secret_key: str
    langfuse_base_url: str
    datadog_api_key: str
    datadog_app_key: str
    datadog_site: str

    @classmethod
    def load(cls, env_file: Path = Path(".env")) -> "Settings":
        merged = {**read_env_file(env_file), **os.environ}
        return cls(
            openrouter_api_key=merged.get("OPENROUTER_API_KEY", ""), model=merged.get("DESKGUARD_MODEL") or DEFAULT_MODEL,
            langfuse_public_key=merged.get("LANGFUSE_PUBLIC_KEY", ""), langfuse_secret_key=merged.get("LANGFUSE_SECRET_KEY", ""),
            langfuse_base_url=merged.get("LANGFUSE_BASE_URL") or merged.get("LANGFUSE_HOST") or "https://cloud.langfuse.com",
            datadog_api_key=merged.get("DD_API_KEY", ""), datadog_app_key=merged.get("DD_APP_KEY", ""),
            datadog_site=merged.get("DD_SITE") or "us5.datadoghq.com")
