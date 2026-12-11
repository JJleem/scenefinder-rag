# SceneFinder: 촬영 로케이션 의미검색·질의응답 서비스

"비 오는 밤 형사가 범인을 쫓는 좁은 골목"처럼 **찍고 싶은 장면을 문장으로 설명**하면
어울리는 촬영 장소를 찾아 주고, 검색된 근거만으로 Gemma가 추천 답변을 작성하는 RAG 서비스입니다.

데이터베이스실무 텀프로젝트 "AI를 활용한 나만의 의미검색·질의응답 서비스 개발" 결과물입니다.
데이터는 모두 생성형 AI로 만든 **가상 데이터**이며, 실존 장소·업체·개인 정보와 관계가 없습니다.

## 구성

| 구분 | 내용 |
| --- | --- |
| 정형 데이터 | `locations` 40곳 (지역, 유형, 실내외, 시간당 대관료, 수용 인원, 주차, 전원, 야간·드론 허용, 3D 스캔 보유) |
| 의미검색 텍스트 | `location_texts` 120건 (장소마다 공간소개 / 답사메모 / 촬영후기 1건씩) |
| 임베딩 | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384차원, 정규화, cosine) |
| 벡터 저장소 | PostgreSQL 16 + pgvector (HNSW, `vector_cosine_ops`) / ChromaDB 1.5 (PersistentClient, cosine) |
| 생성 모델 | `gemma4:e2b` (Ollama, `/api/chat`, temperature 0.2) |
| UI | Streamlit: 질문 입력, 저장소 선택(pgvector / ChromaDB / 비교), 정형 조건 필터, 유사도 표, Gemma 답변, 근거 표시 |

```
질문 ─▶ 임베딩(MiniLM, 384d) ─▶ pgvector 또는 ChromaDB  Top-K 검색 (+ 정형 조건 필터)
                                        │
                                        ▼
                    근거 블록 [근거 1..K] + 환각 금지 시스템 프롬프트 ─▶ Gemma(gemma4:e2b) ─▶ 답변 + 근거 표시
```

## 실행 (Ubuntu 22.04)

```bash
# 1) PostgreSQL 16 + pgvector, Ollama 준비
sudo -u postgres psql -c "CREATE USER aidb_user WITH PASSWORD 'aidb_1234';"
sudo -u postgres psql -c "CREATE DATABASE ai_db OWNER aidb_user;"
sudo -u postgres psql -d ai_db -c "CREATE EXTENSION IF NOT EXISTS vector;"
ollama pull gemma4:e2b

# 2) 파이썬 환경
python3 -m venv ~/venv_sf && source ~/venv_sf/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements.txt

# 3) 데이터 생성 → 두 저장소 적재 → 실험 → 앱
python data/make_data.py
python load_data.py
python run_tests.py
streamlit run app.py
```

환경 변수로 바꿀 수 있는 값: `DATABASE_URL`, `CHROMA_PATH`, `EMBEDDING_MODEL`, `OLLAMA_URL`, `OLLAMA_MODEL`, `OLLAMA_TIMEOUT`.

## 파일

- `data/make_data.py`: AI가 생성한 데이터를 CSV로 저장 (생성 프롬프트는 `prompts/data_generation_prompt.md`)
- `sql/01_schema.sql`: 테이블·인덱스 정의
- `load_data.py`: 같은 텍스트·같은 벡터를 pgvector와 ChromaDB에 적재
- `scenefinder/search.py`: 두 저장소 검색 (같은 필터 조건을 SQL WHERE / Chroma `where`로 변환)
- `scenefinder/rag.py`: 근거 블록 구성, 환각 금지 프롬프트, Ollama 호출
- `run_tests.py`: 테스트 질문 9개를 두 저장소로 검색해 `results/`에 저장
- `app.py`: Streamlit 앱

## 실험 요약

- 9개 질문 모두 pgvector와 ChromaDB의 Top-5가 **순서까지 동일**했습니다 (같은 벡터, 120건 규모에서는 HNSW 근사 오차가 드러나지 않음).
- 성공: 장면·분위기 질문(추격 골목, 바다 이별 장면)은 의도한 장소가 1위.
- 실패 1: "공포 영화를 찍을 버려진 으스스한 곳"에서 무관한 제주 민박 후기가 1위. 이 문서는 짧고 추상적인 질문 대부분에 0.6~0.77의 높은 유사도를 보이는 허브(hub) 문서였습니다.
- 실패 2: "10만원 이하"처럼 숫자 조건은 임베딩이 이해하지 못함 → 정형 컬럼 필터(`fee_per_hour <= 100000`)로 처리하자 결과가 모두 조건을 만족.
