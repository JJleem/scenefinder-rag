-- SceneFinder: 촬영 로케이션 의미검색 서비스 스키마 (PostgreSQL 16 + pgvector)
-- 주의: 기존 테이블을 삭제하고 다시 만든다.
CREATE EXTENSION IF NOT EXISTS vector;

DROP TABLE IF EXISTS location_texts;
DROP TABLE IF EXISTS locations;

-- 정형 데이터: 장소 기본 정보 (필터·조인용)
CREATE TABLE locations (
  loc_id          TEXT PRIMARY KEY,           -- L01 ~ L40
  name            TEXT NOT NULL,
  region          TEXT NOT NULL,              -- 시·도 + 시·군·구
  category        TEXT NOT NULL,              -- 골목, 한옥, 창고·공장 ...
  indoor_outdoor  TEXT NOT NULL CHECK (indoor_outdoor IN ('실내', '실외', '실내외')),
  fee_per_hour    INT  NOT NULL CHECK (fee_per_hour >= 0),
  max_crew        INT  NOT NULL CHECK (max_crew > 0),
  parking         BOOLEAN NOT NULL,
  power           BOOLEAN NOT NULL,           -- 촬영용 전원 사용 가능
  night_shoot     BOOLEAN NOT NULL,           -- 야간 촬영 허용
  drone           BOOLEAN NOT NULL,           -- 드론 촬영 허용
  scan_3d         BOOLEAN NOT NULL            -- 3D 스캔(가상 답사) 보유
);

-- 의미검색용 텍스트 + 임베딩 (paraphrase-multilingual-MiniLM-L12-v2, 384차원)
CREATE TABLE location_texts (
  text_id          TEXT PRIMARY KEY,          -- T001 ~ T120
  loc_id           TEXT NOT NULL REFERENCES locations(loc_id) ON DELETE CASCADE,
  doc_type         TEXT NOT NULL CHECK (doc_type IN ('공간소개', '답사메모', '촬영후기')),
  content          TEXT NOT NULL,
  embedding        VECTOR(384) NOT NULL,
  embedding_model  TEXT NOT NULL,
  embedded_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_locations_filters ON locations (indoor_outdoor, night_shoot, drone);
CREATE INDEX idx_location_texts_loc ON location_texts (loc_id);
CREATE INDEX idx_location_texts_embedding_hnsw
  ON location_texts USING HNSW (embedding vector_cosine_ops);
