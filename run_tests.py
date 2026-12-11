"""테스트 질문을 두 저장소로 검색해 결과를 비교하고 CSV로 저장한다.
  python3 run_tests.py            -> results/test_results.csv, results/compare_summary.csv 출력
"""
from __future__ import annotations

import csv
from pathlib import Path

from scenefinder.search import Filters, search

TESTS = [
    ("Q1", "비 오는 밤 형사가 범인을 쫓는 추격 장면을 찍을 좁고 낡은 골목", Filters()),
    ("Q2", "1970년대 시대극에 어울리는 오래된 실내 공간", Filters(indoor_outdoor="실내")),
    ("Q3", "이별 장면에 어울리는 바다가 보이는 쓸쓸한 장소", Filters()),
    ("Q4", "공포 영화를 찍을 버려진 으스스한 곳", Filters()),
    ("Q5", "대형 장비와 세트를 넣을 수 있는 넓은 실내 공간", Filters(indoor_outdoor="실내", min_crew=30)),
    ("Q6", "드론으로 넓은 자연 풍경을 찍고 싶어요", Filters(drone=True)),
    ("Q7", "조용히 대사 녹음하기 좋은 곳", Filters()),
    ("Q8", "10만원 이하로 저렴하게 빌릴 수 있는 곳", Filters()),
    # 개선: 가격 조건은 의미검색 대신 PostgreSQL 정형 컬럼 필터로 처리
    ("Q8-개선", "저렴하게 빌릴 수 있는 촬영 장소", Filters(max_fee=100000)),
]

OUT = Path(__file__).parent / "results"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    detail, summary = [], []
    for qid, q, f in TESTS:
        res = {s: search(s, q, 5, f) for s in ("pgvector", "ChromaDB")}
        print(f"\n=== {qid}: {q}  filters={f}")
        for s, r in res.items():
            print(f"  [{s}]")
            for i, row in enumerate(r["rows"], 1):
                print(f"   {i}. {row['similarity']:.4f} {row['text_id']} {row['name']} ({row['doc_type']}) {row['content'][:40]}")
                detail.append([qid, q, s, i, row["text_id"], row["name"], row["doc_type"], row["similarity"], row["content"]])
        a = [x["text_id"] for x in res["pgvector"]["rows"]]
        b = [x["text_id"] for x in res["ChromaDB"]["rows"]]
        summary.append([qid, q, len(set(a) & set(b)), a == b, " ".join(a), " ".join(b)])
        print(f"  -> 겹침 {len(set(a) & set(b))}/5, 순서 동일={a == b}")
    with open(OUT / "test_results.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["qid", "question", "store", "rank", "text_id", "name", "doc_type", "similarity", "content"])
        w.writerows(detail)
    with open(OUT / "compare_summary.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["qid", "question", "overlap@5", "same_order", "pgvector_ids", "chroma_ids"])
        w.writerows(summary)


if __name__ == "__main__":
    main()
