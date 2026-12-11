"""공통 설정과 임베딩 (수업 9~11주차와 동일한 임베딩 모델 사용)."""
from __future__ import annotations

import csv
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://aidb_user:aidb_1234@localhost:5432/ai_db")
CHROMA_PATH = os.getenv("CHROMA_PATH", str(Path.home() / "scenefinder_chroma"))
CHROMA_COLLECTION = "scenefinder_location_texts"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
EMBEDDING_DIM = 384
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma4:e2b")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "600"))

BOOL_COLS = ("parking", "power", "night_shoot", "drone", "scan_3d")
INT_COLS = ("fee_per_hour", "max_crew")


def read_locations() -> list[dict]:
    with open(DATA_DIR / "locations.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for c in INT_COLS:
            r[c] = int(r[c])
        for c in BOOL_COLS:
            r[c] = r[c] == "True"
    return rows


def read_texts() -> list[dict]:
    with open(DATA_DIR / "location_texts.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=1)
def get_model():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDING_MODEL)
    dim = model.get_embedding_dimension() if hasattr(model, "get_embedding_dimension") else model.get_sentence_embedding_dimension()
    if dim != EMBEDDING_DIM:
        raise ValueError(f"임베딩 차원 {dim} != {EMBEDDING_DIM}")
    return model


def embed_texts(texts: list[str]) -> list[list[float]]:
    vecs = get_model().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
    return [[float(v) for v in vec] for vec in vecs]


def embed_query(text: str) -> list[float]:
    if not text.strip():
        raise ValueError("질문이 비어 있습니다.")
    return [float(v) for v in get_model().encode(text, normalize_embeddings=True)]


def to_pgvector(vec: list[float]) -> str:
    return "[" + ",".join(f"{v:.8f}" for v in vec) + "]"
