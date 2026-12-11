"""pgvector vs ChromaDB 검색 지연 비교 (같은 질문 벡터로 DB 검색 시간만 20회 평균)."""
import statistics as stt
from run_tests import TESTS
from scenefinder.search import search

for store in ("pgvector", "ChromaDB"):
    search(store, "워밍업", 5)
    ts = []
    for _ in range(3):
        for _, q, f in TESTS:
            ts.append(search(store, q, 5, f)["search_sec"] * 1000)
    print(f"{store:9s} n={len(ts)} mean={stt.mean(ts):.1f}ms median={stt.median(ts):.1f}ms p95={sorted(ts)[int(len(ts)*.95)]:.1f}ms")
