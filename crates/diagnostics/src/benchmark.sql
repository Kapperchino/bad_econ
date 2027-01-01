CREATE TEMP TABLE samples AS
SELECT run_id, member.key::INTEGER + 1 AS sample, 'benchmark' AS arm, member.value AS doc
FROM incoming, json_each(payload) member WHERE json_type(payload)='ARRAY'
UNION ALL
SELECT run_id, 1, 'replay', payload FROM incoming WHERE json_exists(payload,'$.trials')
UNION ALL
SELECT run_id, 1, unnest(['baseline','candidate']), unnest([payload->'baseline', payload->'candidate'])
FROM incoming WHERE json_exists(payload,'$.baseline');
SELECT CASE WHEN count(*)=0 THEN error('expected a replay, comparison or benchmark') END FROM samples HAVING count(*)=0;

CREATE TABLE IF NOT EXISTS benchmarks (
    run_id BIGINT, sample INTEGER, arm VARCHAR, device VARCHAR, workgroup INTEGER, people UBIGINT,
    population_rows UBIGINT, firm_rows UBIGINT, starting_day UBIGINT, scenario_hash VARCHAR,
    start_hash VARCHAR, state_hash_version VARCHAR, primed VARCHAR, median_day_ms DOUBLE NOT NULL,
    mean_day_ms DOUBLE, peak_reserved_bytes UBIGINT, peak_in_use_bytes UBIGINT, startup JSON, first_day_seconds DOUBLE
);
INSERT INTO benchmarks
WITH items AS (SELECT *, coalesce(doc->'start',doc) AS meta FROM samples)
SELECT run_id,sample,arm,meta->>'device',doc->>'workgroup',meta->>'people',
    meta->>'population_rows',meta->>'firm_rows',meta->>'starting_day',meta->>'scenario_hash',
    meta->>'state_hash',meta->>'state_hash_version',doc->>'primed',
    coalesce(doc->>'median_day_ms',doc->>'median_day_milliseconds'),
    coalesce((doc->>'mean_day_ms')::DOUBLE,(doc->>'seconds')::DOUBLE * 1000/(doc->>'days')::DOUBLE),
    coalesce((doc->>'peak_reserved_bytes')::UBIGINT, list_max((doc->>'$.daily[*].memory.reserved_bytes')::UBIGINT[])),
    coalesce((doc->>'peak_in_use_bytes')::UBIGINT, list_max((doc->>'$.daily[*].memory.in_use_bytes')::UBIGINT[])),
    doc->'startup',doc->>'first_day_seconds'
FROM items;
CREATE TABLE IF NOT EXISTS comparisons (
    run_id BIGINT, median_speedup DOUBLE, mean_speedup DOUBLE, reserved_bytes_delta HUGEINT,
    in_use_bytes_delta HUGEINT, baseline_bin VARCHAR, candidate_bin VARCHAR
);
INSERT INTO comparisons
SELECT run_id, payload->>'median_speedup',payload->>'mean_speedup',payload->>'reserved_bytes_delta',
    payload->>'in_use_bytes_delta',payload->>'baseline_bin',payload->>'candidate_bin'
FROM incoming WHERE json_exists(payload,'$.baseline');

CREATE TEMP TABLE trials AS
WITH grouped AS (
    SELECT run_id,sample,arm, CASE WHEN arm='benchmark' THEN [doc] ELSE (doc->'trials')::JSON[] END AS items FROM samples
)
SELECT run_id,sample,arm,generate_subscripts(items,1) AS trial,unnest(items) AS doc FROM grouped;
CREATE TABLE IF NOT EXISTS benchmark_trials (
    run_id BIGINT, sample INTEGER, arm VARCHAR, trial BIGINT, reset_seconds DOUBLE, readback_bytes UBIGINT,
    final_state_hash VARCHAR NOT NULL
);
INSERT INTO benchmark_trials
SELECT run_id,sample,arm,trial,doc->>'reset_seconds',doc->>'readback_bytes',doc->>'final_state_hash' FROM trials;

CREATE TEMP TABLE days AS
SELECT run_id,sample,arm,trial,unnest(json_transform(doc->'daily',
    '[{"day":"UBIGINT","audit":"VARCHAR","milliseconds":"DOUBLE","seconds":"DOUBLE",
    "reserved_bytes":"UBIGINT","in_use_bytes":"UBIGINT","memory":{"reserved_bytes":"UBIGINT","in_use_bytes":"UBIGINT"},
    "phases":[{"phase":"VARCHAR","milliseconds":"DOUBLE","events":"UBIGINT","frontier_depth":"UBIGINT"}]}]')) AS d FROM trials;
CREATE TABLE IF NOT EXISTS benchmark_days (
    run_id BIGINT, sample INTEGER, arm VARCHAR, trial BIGINT, day UBIGINT NOT NULL, audit VARCHAR,
    milliseconds DOUBLE NOT NULL, reserved_bytes UBIGINT, in_use_bytes UBIGINT
);
INSERT INTO benchmark_days
SELECT run_id,sample,arm,trial,d.day,d.audit,coalesce(d.milliseconds,1000*d.seconds),
    coalesce(d.reserved_bytes,d.memory.reserved_bytes),coalesce(d.in_use_bytes,d.memory.in_use_bytes)
FROM days;
CREATE TABLE IF NOT EXISTS benchmark_phases (
    run_id BIGINT, sample INTEGER, arm VARCHAR, trial BIGINT, day UBIGINT, phase_id BIGINT, phase VARCHAR,
    milliseconds DOUBLE, events UBIGINT, frontier_depth UBIGINT
);
INSERT INTO benchmark_phases
SELECT run_id,sample,arm,trial,d.day,generate_subscripts(d.phases,1),unnest(d.phases,recursive:=true) FROM days;
CREATE TABLE IF NOT EXISTS benchmark_systems (
    run_id BIGINT, sample INTEGER, arm VARCHAR, system VARCHAR,
    launches_per_day DOUBLE, groups_per_launch DOUBLE, microseconds_per_day DOUBLE
);
INSERT INTO benchmark_systems
SELECT run_id,sample,arm,unnest(json_transform(doc->'systems',
    '[{"system":"VARCHAR","launches_per_day":"DOUBLE","groups_per_launch":"DOUBLE","microseconds_per_day":"DOUBLE"}]'),recursive:=true) FROM samples;

CREATE OR REPLACE VIEW packing_plans AS
SELECT c.run_id, payload->>'$.packing.system' AS system, payload->>'$.packing.selected' AS selected,
       b.device, b.workgroup, b.start_hash, c.median_speedup, c.mean_speedup
FROM comparisons c JOIN run_documents USING (run_id) JOIN benchmarks b USING (run_id)
WHERE b.arm='baseline' AND json_exists(payload, '$.packing.system');
