"""pgvector / ChromaDB 의미검색. 같은 질문 벡터와 같은 필터 조건으로 두 저장소를 검색한다."""
from __future__ import annotations

import time
from dataclasses import dataclass

from .common import CHROMA_COLLECTION, CHROMA_PATH, DATABASE_URL, embed_query, to_pgvector


@dataclass
class Filters:
    indoor_outdoor: str | None = None   # '실내' 또는 '실외' (실내외 장소는 둘 다 포함)
    night_shoot: bool | None = None
    drone: bool | None = None
    scan_3d: bool | None = None
    max_fee: int | None = None          # 시간당 대관료 상한
    min_crew: int | None = None         # 필요한 최소 수용 인원

    def io_values(self) -> list[str] | None:
        if not self.indoor_outdoor:
            return None
        return [self.indoor_outdoor, "실내외"]


def search_pgvector(question: str, top_k: int = 5, f: Filters | None = None) -> dict:
    import psycopg
    from psycopg.rows import dict_row

    f = f or Filters()
    t0 = time.time()
    qvec = to_pgvector(embed_query(question))
    t_embed = time.time() - t0
    sql = """
        SELECT t.text_id, t.loc_id, l.name, l.region, l.category, l.indoor_outdoor, l.fee_per_hour,
               l.max_crew, l.night_shoot, l.drone, l.scan_3d, t.doc_type, t.content,
               round((t.embedding <=> %(q)s::vector)::numeric, 4)       AS distance,
               round((1 - (t.embedding <=> %(q)s::vector))::numeric, 4) AS similarity
        FROM location_texts t
        JOIN locations l ON l.loc_id = t.loc_id
        WHERE (%(io)s::text[] IS NULL OR l.indoor_outdoor = ANY(%(io)s::text[]))
          AND (%(night)s::boolean IS NULL OR l.night_shoot = %(night)s::boolean)
          AND (%(drone)s::boolean IS NULL OR l.drone = %(drone)s::boolean)
          AND (%(scan)s::boolean IS NULL OR l.scan_3d = %(scan)s::boolean)
          AND (%(fee)s::int IS NULL OR l.fee_per_hour <= %(fee)s::int)
          AND (%(crew)s::int IS NULL OR l.max_crew >= %(crew)s::int)
        ORDER BY t.embedding <=> %(q)s::vector, t.text_id
        LIMIT %(k)s
    """
    params = {"q": qvec, "io": f.io_values(), "night": f.night_shoot, "drone": f.drone,
              "scan": f.scan_3d, "fee": f.max_fee, "crew": f.min_crew, "k": top_k}
    t1 = time.time()
    with psycopg.connect(DATABASE_URL) as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(sql, params)
        rows = [dict(r) for r in cur.fetchall()]
    for r in rows:
        r["distance"], r["similarity"] = float(r["distance"]), float(r["similarity"])
    return {"store": "pgvector", "rows": rows, "embed_sec": t_embed, "search_sec": time.time() - t1,
            "query": " ".join(sql.split())}


def _chroma_where(f: Filters) -> dict | None:
    conds = []
    if f.io_values():
        conds.append({"indoor_outdoor": {"$in": f.io_values()}})
    for key, val in (("night_shoot", f.night_shoot), ("drone", f.drone), ("scan_3d", f.scan_3d)):
        if val is not None:
            conds.append({key: {"$eq": val}})
    if f.max_fee is not None:
        conds.append({"fee_per_hour": {"$lte": f.max_fee}})
    if f.min_crew is not None:
        conds.append({"max_crew": {"$gte": f.min_crew}})
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"$and": conds}


def search_chroma(question: str, top_k: int = 5, f: Filters | None = None) -> dict:
    import chromadb

    f = f or Filters()
    t0 = time.time()
    qvec = embed_query(question)
    t_embed = time.time() - t0
    col = chromadb.PersistentClient(path=CHROMA_PATH).get_collection(CHROMA_COLLECTION)
    where = _chroma_where(f)
    t1 = time.time()
    res = col.query(query_embeddings=[qvec], n_results=top_k, where=where,
                    include=["documents", "metadatas", "distances"])
    rows = []
    for tid, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
        rows.append({
            "text_id": tid, "loc_id": meta["loc_id"], "name": meta["name"], "region": meta["region"],
            "category": meta["category"], "indoor_outdoor": meta["indoor_outdoor"],
            "fee_per_hour": meta["fee_per_hour"], "max_crew": meta["max_crew"],
            "night_shoot": meta["night_shoot"], "drone": meta["drone"], "scan_3d": meta["scan_3d"],
            "doc_type": meta["doc_type"], "content": doc,
            "distance": round(float(dist), 4), "similarity": round(1 - float(dist), 4),
        })
    return {"store": "ChromaDB", "rows": rows, "embed_sec": t_embed, "search_sec": time.time() - t1,
            "query": f"collection.query(n_results={top_k}, where={where})"}


def search(store: str, question: str, top_k: int = 5, f: Filters | None = None) -> dict:
    return search_pgvector(question, top_k, f) if store == "pgvector" else search_chroma(question, top_k, f)
