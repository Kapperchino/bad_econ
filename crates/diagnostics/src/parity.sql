CREATE TABLE IF NOT EXISTS parity_plans (run_id BIGINT PRIMARY KEY, plan JSON NOT NULL);
INSERT INTO parity_plans SELECT run_id,payload->'plan' FROM incoming;
CREATE TEMP TABLE parity_series AS
WITH drifts AS (SELECT run_id,unnest((payload->'drifts')::JSON[]) AS drift FROM incoming),
steps AS (SELECT run_id,drift->>'field' AS field,unnest((drift->'steps')::JSON[]) AS details FROM drifts)
SELECT run_id,'measure' AS scope, m.key AS metric, NULL AS phase, NULL AS system,m.value AS gaps
FROM incoming,json_each(payload->'measures') m
UNION ALL
SELECT run_id,'day',drift->>'field',NULL,NULL,drift->'day' FROM drifts
UNION ALL
SELECT run_id,'step',field,details->>'$.step.System.phase',coalesce(details->>'$.step.System.name',details->>'step'),details->'gaps' FROM steps;
CREATE TABLE IF NOT EXISTS parity_gaps (
    run_id BIGINT, scope VARCHAR, metric VARCHAR, phase VARCHAR, system VARCHAR,
    target VARCHAR, alone DOUBLE, grouped DOUBLE, error DOUBLE
);
INSERT INTO parity_gaps
SELECT run_id,scope,metric,phase,system,json_extract_string(plan->'groups', g.key::BIGINT),
    g.value->>'alone',g.value->>'grouped',g.value->>'error'
FROM parity_series JOIN parity_plans USING(run_id), json_each(gaps) g;
CREATE TABLE IF NOT EXISTS parity_distributions (
    run_id BIGINT, target VARCHAR, seed UBIGINT, closing_rows UBIGINT, savings DOUBLE, production_mix DOUBLE,
    production_volume DOUBLE, consumption_volume DOUBLE, bread_by_savings DOUBLE[]
);
INSERT INTO parity_distributions
SELECT run_id,d->>'groups',d->>'seed',d->>'closing_rows',d->>'savings',d->>'production_mix',
    d->>'production_volume',d->>'$.consumption.volume',(d->'$.consumption.bread_by_savings')::DOUBLE[]
FROM (SELECT run_id,unnest((payload->'distributions')::JSON[]) AS d FROM incoming);
