create extension if not exists vector;

create table if not exists sources (
  id text primary key,
  kind text not null,
  title text not null,
  url text not null,
  licence text not null,
  fetched_at date,
  sha256 text
);

create table if not exists chunks (
  id text primary key,
  source_id text not null references sources(id),
  kind text not null check (kind in ('article', 'pdf', 'chart')),
  title text not null,
  url text not null,
  heading text,
  anchor text,
  page int,
  year int,
  text text not null,
  embedding vector(768) not null,
  tsv tsvector generated always as (to_tsvector('english', coalesce(heading, '') || ' ' || text)) stored
);
create index if not exists chunks_embedding_hnsw on chunks using hnsw (embedding vector_cosine_ops);
create index if not exists chunks_tsv_gin on chunks using gin (tsv);

create table if not exists rate_counters (
  key text primary key,
  count int not null,
  expires_at timestamptz not null
);
