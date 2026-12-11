"""CSV -> PostgreSQL(정형 + pgvector) / ChromaDB 적재.

같은 텍스트·같은 임베딩 벡터를 두 저장소에 넣어 검색 결과를 공정하게 비교한다.
  python3 load_data.py            # 두 저장소 모두 적재
  python3 load_data.py --only pg  # PostgreSQL만
  python3 load_data.py --only chroma
"""
from __future__ import annotations

import argparse
import time

from scenefinder.common import (
    CHROMA_COLLECTION, CHROMA_PATH, DATABASE_URL, EMBEDDING_MODEL, ROOT,
    embed_texts, read_locations, read_texts, to_pgvector,
)


def load_postgres(locations, texts, vectors) -> None:
    import psycopg

    with psycopg.connect(DATABASE_URL) as conn, conn.cursor() as cur:
        cur.execute((ROOT / "sql" / "01_schema.sql").read_text(encoding="utf-8"))
        cur.executemany(
            """INSERT INTO locations (loc_id, name, region, category, indoor_outdoor, fee_per_hour,
                                      max_crew, parking, power, night_shoot, drone, scan_3d)
               VALUES (%(loc_id)s, %(name)s, %(region)s, %(category)s, %(indoor_outdoor)s, %(fee_per_hour)s,
                       %(max_crew)s, %(parking)s, %(power)s, %(night_shoot)s, %(drone)s, %(scan_3d)s)""",
            locations,
        )
        cur.executemany(
            """INSERT INTO location_texts (text_id, loc_id, doc_type, content, embedding, embedding_model)
               VALUES (%s, %s, %s, %s, %s::vector, %s)""",
            [(t["text_id"], t["loc_id"], t["doc_type"], t["content"], to_pgvector(v), EMBEDDING_MODEL)
             for t, v in zip(texts, vectors)],
        )
        cur.execute("SELECT (SELECT count(*) FROM locations), (SELECT count(*) FROM location_texts)")
        n_loc, n_txt = cur.fetchone()
    print(f"[PostgreSQL] locations={n_loc}, location_texts(pgvector)={n_txt}")


def load_chroma(locations, texts, vectors) -> None:
    import chromadb

    by_id = {loc["loc_id"]: loc for loc in locations}
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        client.delete_collection(CHROMA_COLLECTION)
    except Exception:
        pass
    col = client.create_collection(CHROMA_COLLECTION, configuration={"hnsw": {"space": "cosine"}})
    metadatas = []
    for t in texts:
        loc = by_id[t["loc_id"]]
        # 필터에 쓰는 정형 속성도 metadata로 복사 (Chroma는 조인이 없으므로)
        metadatas.append({
            "loc_id": t["loc_id"], "doc_type": t["doc_type"], "name": loc["name"], "region": loc["region"],
            "category": loc["category"], "indoor_outdoor": loc["indoor_outdoor"],
            "fee_per_hour": loc["fee_per_hour"], "max_crew": loc["max_crew"],
            "night_shoot": loc["night_shoot"], "drone": loc["drone"], "scan_3d": loc["scan_3d"],
            "embedding_model": EMBEDDING_MODEL,
        })
    col.add(ids=[t["text_id"] for t in texts], documents=[t["content"] for t in texts],
            embeddings=vectors, metadatas=metadatas)
    print(f"[ChromaDB] collection={CHROMA_COLLECTION}, records={col.count()}, path={CHROMA_PATH}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["pg", "chroma"])
    args = ap.parse_args()

    locations, texts = read_locations(), read_texts()
    print(f"CSV 읽기: locations={len(locations)}, texts={len(texts)}")
    t0 = time.time()
    vectors = embed_texts([t["content"] for t in texts])
    print(f"임베딩 생성: {len(vectors)}개 x {len(vectors[0])}차원 ({time.time() - t0:.1f}초, {EMBEDDING_MODEL})")
    if args.only in (None, "pg"):
        load_postgres(locations, texts, vectors)
    if args.only in (None, "chroma"):
        load_chroma(locations, texts, vectors)


if __name__ == "__main__":
    main()
