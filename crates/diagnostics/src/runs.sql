BEGIN TRANSACTION;
CREATE SEQUENCE IF NOT EXISTS run_ids;
CREATE TABLE IF NOT EXISTS runs (
    run_id BIGINT PRIMARY KEY, captured_at TIMESTAMPTZ NOT NULL,
    kind VARCHAR NOT NULL, label VARCHAR, version VARCHAR, command VARCHAR[]
);
CREATE TABLE IF NOT EXISTS run_documents (run_id BIGINT PRIMARY KEY, payload JSON NOT NULL);
SET VARIABLE run_id = nextval('run_ids');
CREATE TEMP VIEW metadata AS SELECT content::JSON AS doc FROM read_text('metadata.json');
CREATE TABLE IF NOT EXISTS captures (run_id BIGINT PRIMARY KEY, tool VARCHAR, program VARCHAR, arguments VARCHAR[]);
INSERT INTO captures
SELECT getvariable('run_id'), doc->>'$.capture.tool', doc->>'$.capture.program', (doc->'$.capture.arguments')::VARCHAR[]
FROM metadata WHERE (doc->>'$.capture.tool') IS NOT NULL;
INSERT INTO runs
SELECT getvariable('run_id'), current_timestamp, doc->>'kind', doc->>'label', doc->>'version',
    (doc->'command')::VARCHAR[]
FROM metadata;
CREATE TEMP TABLE incoming AS
SELECT getvariable('run_id') AS run_id, content::JSON AS payload FROM read_text('report.json');
INSERT INTO run_documents FROM incoming;
CREATE OR REPLACE VIEW run_summary AS
SELECT run_id, captured_at, kind, label,
    coalesce(payload->>'device', payload->>'backend', payload->>'$.start.device',
             payload->>'$[0].device', payload->>'$.baseline.start.device') AS device,
    coalesce(payload->>'workgroup', payload->>'$[0].workgroup')::UINTEGER AS workgroup,
    coalesce(payload->>'scenario_hash', payload->>'$.start.scenario_hash', payload->>'$.baseline.start.scenario_hash') AS scenario_hash,
    payload->>'outcome' AS outcome
FROM runs JOIN run_documents USING (run_id);
