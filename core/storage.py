"""Portable checkout paths, atomic ledger writes and local process serialization."""

import json
import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from dotenv import load_dotenv
from pydantic import BaseModel


def project_root() -> Path:
    if root := os.getenv("OSVF_ROOT"):
        return Path(root).resolve()
    for path in [Path.cwd(), *Path.cwd().parents, Path(__file__).resolve().parents[1]]:
        if (path / "config/models.yaml").is_file():
            return path
    raise ValueError("找不到工作区，请设置 OSVF_ROOT")


def load_environment(root: Path) -> None:
    load_dotenv(root / ".env", override=False, encoding="utf-8-sig")


def read_json(path: Path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"JSON 键重复 {key}")
            result[key] = value
        return result

    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


def read_model[T: BaseModel](path: Path, model: type[T]) -> T:
    try:
        return model.model_validate(read_json(path))
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as f:
        tmp = Path(f.name)
        try:
            f.write(body.encode())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def ledger_lock(directory: Path):
    """SQLite releases the OS lock even on worker crash. No database state is needed."""
    directory.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(directory / ".ledger.lock.local", timeout=30)) as db:
        db.execute("BEGIN IMMEDIATE")
        try:
            yield
        finally:
            db.rollback()
