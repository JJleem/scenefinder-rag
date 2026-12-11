"""SceneFinder - 촬영 로케이션 의미검색·질의응답 (Streamlit)
실행: streamlit run app.py
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from scenefinder.common import EMBEDDING_MODEL, OLLAMA_MODEL, get_model
from scenefinder.rag import SYSTEM_PROMPT, build_context, generate_answer
from scenefinder.search import Filters, search

st.set_page_config(page_title="SceneFinder · 로케이션 의미검색", page_icon="🎬", layout="wide")

EXAMPLES = [
    "비 오는 밤 형사가 범인을 쫓는 추격 장면을 찍을 좁고 낡은 골목",
    "1970년대 시대극에 어울리는 오래된 실내 공간",
    "이별 장면에 어울리는 바다가 보이는 쓸쓸한 장소",
    "공포 영화를 찍을 버려진 으스스한 곳",
    "대형 장비와 세트를 넣을 수 있는 넓은 실내 공간",
    "드론으로 넓은 자연 풍경을 찍고 싶어요",
    "조용히 대사 녹음하기 좋은 곳",
    "10만원 이하로 저렴하게 빌릴 수 있는 곳",
    "저렴하게 빌릴 수 있는 촬영 장소",
    "연인이 고백하는 로맨틱한 야경 명소",
]


@st.cache_resource(show_spinner="임베딩 모델 로딩 중...")
def warmup():
    get_model()
    return True


warmup()

with st.sidebar:
    st.header("⚙️ 검색 설정")
    STORES = ["pgvector", "ChromaDB", "두 저장소 비교"]
    qp = st.query_params
    store = st.radio("검색 저장소", STORES, index=STORES.index(qp.get("store", "pgvector")) if qp.get("store") in STORES else 0)
    top_k = st.slider("검색 결과 수 (Top-K)", 3, 10, 5)
    st.subheader("정형 조건 필터 (PostgreSQL 컬럼)")
    IO = ["상관없음", "실내", "실외"]
    io = st.selectbox("실내/실외", IO, index=IO.index(qp.get("io")) if qp.get("io") in IO else 0)
    night = st.selectbox("야간 촬영", ["상관없음", "가능해야 함"])
    drone = st.selectbox("드론 촬영", ["상관없음", "가능해야 함"], index=1 if qp.get("drone") == "1" else 0)
    scan = st.checkbox("3D 스캔(가상 답사) 보유 장소만")
    use_fee = st.checkbox("시간당 대관료 상한", value="fee" in qp)
    max_fee = st.slider("최대 대관료(원/시간)", 50000, 700000, int(qp.get("fee", 100000)), 10000, disabled=not use_fee)
    use_crew = st.checkbox("최소 수용 인원", value="crew" in qp)
    min_crew = st.slider("필요 인원(명)", 5, 50, int(qp.get("crew", 30)), 5, disabled=not use_crew)
    use_llm = st.checkbox("Gemma 답변 생성", value=True)
    st.caption(f"임베딩: `{EMBEDDING_MODEL.split('/')[-1]}` (384차원, cosine)\n\n생성 모델: `{OLLAMA_MODEL}` (Ollama)")

filters = Filters(
    indoor_outdoor=None if io == "상관없음" else io,
    night_shoot=True if night != "상관없음" else None,
    drone=True if drone != "상관없음" else None,
    scan_3d=True if scan else None,
    max_fee=max_fee if use_fee else None,
    min_crew=min_crew if use_crew else None,
)

st.title("🎬 SceneFinder")
st.markdown("##### 장면을 말로 설명하면, 어울리는 촬영 로케이션을 찾아 드립니다")
st.caption("가상 로케이션 에이전시 '씬파인더' 보유 장소 40곳 · 장소 설명/답사메모/촬영후기 120건 (생성형 AI로 만든 가상 데이터)")

# 공유 링크 지원: ?q=질문 으로 열면 바로 검색한다 (store 등 사이드바 값은 ?store=ChromaDB 처럼 지정)
qp_q = st.query_params.get("q", "")
ex = st.selectbox("예시 질문 (선택하면 입력창에 채워집니다)", ["직접 입력"] + EXAMPLES)
question = st.text_area("어떤 장면을 찍고 싶으세요?", value=qp_q or ("" if ex == "직접 입력" else ex), height=80)
go = st.button("🔍 검색하고 답변 받기", type="primary")
if qp_q and st.session_state.get("_qp_done") != qp_q:
    st.session_state["_qp_done"] = qp_q
    go = True


def table(res: dict) -> pd.DataFrame:
    return pd.DataFrame([
        {"순위": i, "장소": r["name"], "지역": r["region"], "유형": r["category"], "실내외": r["indoor_outdoor"],
         "문서": r["doc_type"], "유사도": r["similarity"], "근거 텍스트": r["content"], "ID": r["text_id"]}
        for i, r in enumerate(res["rows"], start=1)
    ])


COLCFG = {
    "유사도": st.column_config.ProgressColumn("유사도", min_value=0.0, max_value=1.0, format="%.3f"),
    "근거 텍스트": st.column_config.TextColumn(width="large"),
}

if go and question.strip():
    stores = ["pgvector", "ChromaDB"] if store == "두 저장소 비교" else [store]
    with st.spinner("의미검색 중..."):
        results = {s: search(s, question, top_k, filters) for s in stores}
    st.session_state["last"] = {"q": question, "results": results, "answer": None}
    if use_llm:
        base = results[stores[0]]
        with st.spinner(f"{OLLAMA_MODEL}가 검색 근거로 답변을 작성 중..."):
            try:
                st.session_state["last"]["answer"] = generate_answer(question, base["rows"])
                st.session_state["last"]["answer_store"] = stores[0]
            except Exception as e:  # noqa: BLE001
                st.session_state["last"]["answer"] = {"answer": f"Ollama 호출 실패: {e}", "model": None, "sec": 0}
                st.session_state["last"]["answer_store"] = stores[0]

last = st.session_state.get("last")
if last:
    st.divider()
    st.markdown(f"**질문:** {last['q']}")
    results = last["results"]
    if len(results) == 2:
        c1, c2 = st.columns(2)
        ids = [{r["text_id"] for r in res["rows"]} for res in results.values()]
        common = ids[0] & ids[1]
        for col, (name, res) in zip((c1, c2), results.items()):
            with col:
                st.subheader(f"📦 {name}")
                st.caption(f"질문 임베딩 {res['embed_sec']*1000:.0f}ms · DB 검색 {res['search_sec']*1000:.0f}ms")
                st.dataframe(table(res)[["순위", "장소", "문서", "유사도", "ID"]], hide_index=True,
                             column_config=COLCFG, use_container_width=True)
        st.info(f"두 저장소 Top-{len(next(iter(results.values()))['rows'])} 중 같은 근거: {len(common)}건 "
                f"({', '.join(sorted(common)) or '없음'})")
    else:
        (name, res), = results.items()
        st.subheader(f"🔎 검색 결과 · {name}")
        st.caption(f"질문 임베딩 {res['embed_sec']*1000:.0f}ms · DB 검색 {res['search_sec']*1000:.0f}ms · "
                   f"필터: {filters}")
        if res["rows"]:
            st.dataframe(table(res), hide_index=True, column_config=COLCFG, use_container_width=True)
        else:
            st.warning("조건에 맞는 결과가 없습니다. 필터를 완화해 보세요.")

    ans = last.get("answer")
    if ans:
        st.subheader("🤖 Gemma 답변")
        if ans.get("model"):
            st.caption(f"{ans['model']} · {last.get('answer_store')} 검색 결과 기반 · {ans['sec']:.1f}초")
        st.success(ans["answer"])
        rows = results[last.get("answer_store", next(iter(results)))]["rows"]
        with st.expander("📄 답변 근거 데이터 (LLM에 전달된 내용)"):
            st.text(build_context(rows))
        with st.expander("🧾 시스템 프롬프트 (환각 방지)"):
            st.text(SYSTEM_PROMPT)
