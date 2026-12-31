CREATE TABLE IF NOT EXISTS profiled_steps (
    run_id BIGINT, days INTEGER, name VARCHAR, launches UBIGINT, elapsed_ns BIGINT
);
INSERT INTO profiled_steps
WITH step AS (
    SELECT run_id, payload->>'days' AS days, unnest((payload->'steps')::JSON[]) AS s FROM incoming
)
SELECT run_id,days,s->>'name',s->>'launches',(s->>'$.elapsed.secs')::BIGINT*1000000000+(s->>'$.elapsed.nanos')::BIGINT FROM step;
