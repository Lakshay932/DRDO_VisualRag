CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS questions (
    question_id     UUID PRIMARY KEY,
    family          TEXT NOT NULL,          -- fold_punch | mirror_water | rotation_series
    sub_type        TEXT NOT NULL,
    difficulty      INT,
    exam_style      TEXT,
    tags            TEXT[],
    correct_option  TEXT,
    stem            TEXT,
    explanation     TEXT,
    embedding_text  TEXT,                   -- the CONSTRUCTED text (Phase 1), not the stub
    image_dir       TEXT,
    params          JSONB,
    created_at      TIMESTAMPTZ,

    text_vec        vector(1024),           -- bge-m3
    image_vec       vector(768),            -- SigLIP (adjust to checkpoint dim)

    fts             tsvector GENERATED ALWAYS AS (
                        to_tsvector('english'::regconfig, coalesce(embedding_text,''))
                    ) STORED
);

CREATE INDEX IF NOT EXISTS questions_fts_idx ON questions USING GIN (fts);
CREATE INDEX IF NOT EXISTS questions_text_vec_idx ON questions USING hnsw (text_vec vector_cosine_ops);
CREATE INDEX IF NOT EXISTS questions_image_vec_idx ON questions USING hnsw (image_vec vector_cosine_ops);
CREATE INDEX IF NOT EXISTS questions_family_idx ON questions (family);
CREATE INDEX IF NOT EXISTS questions_sub_type_idx ON questions (sub_type);
CREATE INDEX IF NOT EXISTS questions_difficulty_idx ON questions (difficulty);
