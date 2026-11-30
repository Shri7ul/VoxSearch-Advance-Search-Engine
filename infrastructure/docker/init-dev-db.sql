-- Disposable local development databases for VoxSearch (M1).
-- Runs once, on first initialization of the data volume.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE DATABASE voxsearch_test;
\connect voxsearch_test
CREATE EXTENSION IF NOT EXISTS vector;
