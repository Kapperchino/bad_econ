CREATE TABLE IF NOT EXISTS throughput (
    run_id BIGINT, sample INTEGER, device VARCHAR, workgroup INTEGER, workload VARCHAR,
    size UBIGINT, trial INTEGER, milliseconds DOUBLE
);
INSERT INTO throughput
WITH samples AS (
    SELECT run_id,m.key::INTEGER+1 AS sample,m.value AS doc,
        CASE WHEN json_exists(m.value,'$.milliseconds_per_observation') THEN 'audit'
             WHEN json_exists(m.value,'$.milliseconds_per_solve') THEN 'analytics'
             ELSE m.value->>'workload' END AS workload
    FROM incoming, json_each(payload) m
)
SELECT run_id,sample,doc->>'device',doc->>'workgroup',workload,
    coalesce(doc->>'households',doc->>'rows'), t.key::INTEGER+1,t.value::DOUBLE
FROM samples, json_each(coalesce(doc->'milliseconds_per_observation',doc->'milliseconds_per_solve',doc->'milliseconds')) t;
