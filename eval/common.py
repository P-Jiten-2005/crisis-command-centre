"""Shared by the evaluation scripts: a separate environment, and facts recorded with every result."""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
ROOT = EVAL_DIR.parent
RESULTS_DIR = EVAL_DIR / "results"
CACHE_DIR = EVAL_DIR / "cache"

EVAL_DATABASE = "crisis_eval"
# Not "localhost": Windows tries IPv6 first, which adds about 2 seconds to every new connection.
EVAL_DATABASE_URL = f"postgresql+psycopg2://{EVAL_DATABASE}:{EVAL_DATABASE}@127.0.0.1:5433/{EVAL_DATABASE}"
APP_CODE = ("agents", "api", "db", "graph", "knowledge_base", "config.py")


def _hash(paths: list[Path]) -> str:
    """Short hash of file names and contents, ignoring Windows/Linux line endings."""
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:12]


def knowledge_hash() -> str:
    """Changes when the seed incidents or protocols change."""
    return _hash(list((ROOT / "knowledge_base" / "data").glob("*.json")))


def app_code_hash() -> str:
    """Changes when any application file changes. Tests, docs and eval scripts do not count."""
    files: list[Path] = []
    for name in APP_CODE:
        path = ROOT / name
        files += [path] if path.is_file() else [*path.rglob("*.py"), *path.rglob("*.json")]
    return _hash(files)


def use_eval_environment() -> None:
    """Point the app at the evaluation database and knowledge base. Call before importing ``api.main``.

    These values win over ``.env``, which stays as it is. All other settings still come from ``.env``.
    """
    os.environ["DATABASE_URL"] = EVAL_DATABASE_URL
    os.environ["CHROMA_PERSIST_DIR"] = str(CACHE_DIR / f"chroma-{knowledge_hash()}")
    os.environ["AUTO_INGEST"] = "true"
    os.environ["MEMORY_WINDOW"] = "0"
    os.environ["LLM_MAX_RETRIES"] = "0"  # hidden retries would spoil timing and use up quota
    os.environ["LOG_LEVEL"] = "ERROR"

    from config import get_settings

    get_settings.cache_clear()
    check_eval_database(get_settings().database_url)


def check_eval_database(url: str) -> None:
    """Refuse to continue on any database except the evaluation one."""
    from sqlalchemy.engine import make_url

    if make_url(url).database != EVAL_DATABASE:
        raise RuntimeError(f"Evaluation may only use the {EVAL_DATABASE} database. Stopped before touching any data.")


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def hardware() -> str:
    """The computer a result was measured on."""
    return f"{platform.system()} {platform.release()}, {platform.processor()}, {os.cpu_count()} CPU threads"


def run_facts(settings: Any) -> dict[str, Any]:
    """What must stay the same within one run, and between runs that are compared."""
    from sqlalchemy.engine import make_url

    return {
        "model": settings.groq_model,
        "settings": {
            "llm_temperature": settings.llm_temperature,
            "llm_reasoning_effort": settings.llm_reasoning_effort,
            "llm_max_retries": settings.llm_max_retries,
            "embedding_model": settings.embedding_model,
            "rag_top_k_incidents": settings.rag_top_k_incidents,
            "rag_top_k_protocols": settings.rag_top_k_protocols,
            "rag_min_similarity": settings.rag_min_similarity,
            "injection_threshold": settings.injection_threshold,
            "memory_window": settings.memory_window,
        },
        "database": make_url(settings.database_url).get_backend_name(),
        "app_code": app_code_hash(),
        "hardware": hardware(),
    }


def git_facts() -> dict[str, Any]:
    """The commit, and whether code or data were changed since. Result files do not count."""
    changed = _git("status", "--porcelain", "--", *APP_CODE, "eval/*.py", "eval/*.jsonl", "eval/data")
    return {"commit": _git("rev-parse", "--short", "HEAD"), "uncommitted_changes": bool(changed)}
