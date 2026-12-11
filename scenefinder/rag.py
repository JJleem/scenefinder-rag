"""검색 근거만 사용해 Gemma(gemma4:e2b, Ollama)로 답변을 생성한다."""
from __future__ import annotations

import time

import requests

from .common import OLLAMA_MODEL, OLLAMA_TIMEOUT, OLLAMA_URL

SYSTEM_PROMPT = """당신은 영상 제작팀을 돕는 촬영 로케이션 추천 도우미입니다.
반드시 아래 [근거] 목록에 있는 정보만 사용해 한국어로 답하세요.
- 근거에 없는 장소, 가격, 시설, 허가 조건은 절대 지어내지 마세요.
- 질문에 맞는 장소가 근거에 없으면 "검색된 근거에서는 조건에 맞는 장소를 찾지 못했습니다"라고 답하세요.
- 추천 장소는 최대 3곳, 각 장소마다 추천 이유를 근거 문장에 기대어 1~2문장으로 쓰고,
  촬영 시 주의할 점(답사메모)이 근거에 있으면 함께 알려주세요.
- 각 추천 끝에 사용한 근거 번호를 [근거 n] 형식으로 표시하세요."""


def build_context(rows: list[dict]) -> str:
    blocks = []
    for i, r in enumerate(rows, start=1):
        flags = []
        flags.append("야간촬영 가능" if r["night_shoot"] else "야간촬영 불가")
        flags.append("드론 가능" if r["drone"] else "드론 불가")
        if r["scan_3d"]:
            flags.append("3D 스캔 보유")
        blocks.append(
            f"[근거 {i}] 장소: {r['name']} ({r['loc_id']}, {r['region']}, {r['category']}, {r['indoor_outdoor']})\n"
            f"정형정보: 시간당 {r['fee_per_hour']:,}원, 최대 {r['max_crew']}명, {', '.join(flags)}\n"
            f"{r['doc_type']}: {r['content']}"
        )
    return "\n\n".join(blocks)


def build_user_prompt(question: str, rows: list[dict]) -> str:
    return f"[근거]\n{build_context(rows)}\n\n[질문]\n{question}"


def generate_answer(question: str, rows: list[dict], model: str = OLLAMA_MODEL) -> dict:
    if not rows:
        return {"answer": "검색된 근거가 없어 답변할 수 없습니다. 필터 조건을 완화해 보세요.", "model": None, "sec": 0.0}
    t0 = time.time()
    resp = requests.post(
        f"{OLLAMA_URL.rstrip('/')}/api/chat",
        json={
            "model": model,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": build_user_prompt(question, rows)}],
            "stream": False,
            "think": False,
            "options": {"temperature": 0.2},
        },
        timeout=OLLAMA_TIMEOUT,
    )
    resp.raise_for_status()
    return {"answer": resp.json()["message"]["content"].strip(), "model": model, "sec": time.time() - t0}
