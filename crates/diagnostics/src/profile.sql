CREATE TABLE IF NOT EXISTS profiles (
    run_id BIGINT PRIMARY KEY, device VARCHAR, backend VARCHAR, workgroup INTEGER,
    subgroup_min INTEGER, subgroup_max INTEGER, elapsed_ns BIGINT NOT NULL,
    busy_ns BIGINT NOT NULL, idle_ns BIGINT NOT NULL, clock_uncertainty_ns BIGINT,
    lost_batches BIGINT, host_timed_batches BIGINT, submissions BIGINT, submit_host_ns BIGINT,
    barriers BIGINT, barrier_host_ns BIGINT, flushes BIGINT, flush_host_ns BIGINT,
    claim_peak_bytes UBIGINT, claim_systems VARCHAR[], uploads JSON, readbacks JSON, synchronizations JSON
);
INSERT INTO profiles
SELECT run_id, payload->>'device', payload->>'backend', payload->>'workgroup',
    payload->>'subgroup_min',payload->>'subgroup_max',payload->>'elapsed_ns',payload->>'busy_ns',
    payload->>'idle_ns',payload->>'clock_uncertainty_ns',payload->>'lost_batches',
    payload->>'host_timed_batches',payload->>'submissions',payload->>'submit_host_ns',
    payload->>'barriers',payload->>'barrier_host_ns',payload->>'flushes',payload->>'flush_host_ns',
    payload->>'$.claim_peak.bytes',(payload->'$.claim_peak.systems')::VARCHAR[],
    payload->'uploads',payload->'readbacks',payload->'synchronizations'
FROM incoming;

CREATE TABLE IF NOT EXISTS gpu_systems (
    run_id BIGINT, system VARCHAR, launches BIGINT, busy_ns BIGINT, exclusive_ns BIGINT,
    "rows" UBIGINT, groups UBIGINT
);
INSERT INTO gpu_systems
SELECT run_id, unnest(json_transform_strict(payload->'systems',
    '[{"name":"VARCHAR","launches":"BIGINT","busy_ns":"BIGINT","exclusive_ns":"BIGINT","rows":"UBIGINT","groups":"UBIGINT"}]'), recursive:=true)
FROM incoming;

CREATE TABLE IF NOT EXISTS gpu_places (
    run_id BIGINT, location VARCHAR, visits BIGINT, launches BIGINT, host_ns BIGINT, busy_ns BIGINT, idle_ns BIGINT
);
INSERT INTO gpu_places
SELECT run_id, unnest(json_transform_strict(payload->'places',
    '[{"location":"VARCHAR","visits":"BIGINT","launches":"BIGINT","host_ns":"BIGINT","busy_ns":"BIGINT","idle_ns":"BIGINT"}]'), recursive:=true)
FROM incoming;

CREATE TABLE IF NOT EXISTS queue_calls (
    run_id BIGINT, call_id BIGINT, operation VARCHAR, location VARCHAR, offset_ns BIGINT, host_ns BIGINT, bytes UBIGINT
);
INSERT INTO queue_calls
WITH parsed AS (
    SELECT run_id, json_transform_strict(payload->'calls',
        '[{"operation":"VARCHAR","location":"VARCHAR","offset_ns":"BIGINT","host_ns":"BIGINT","bytes":"UBIGINT"}]') AS calls FROM incoming
)
SELECT run_id, generate_subscripts(calls, 1), unnest(calls, recursive:=true) FROM parsed;

CREATE TEMP TABLE batches AS
WITH parsed AS (
    SELECT run_id, json_transform_strict(payload->'batches',
    '[{"submitted_ns":"BIGINT","completion_observed_ns":"BIGINT","clock":"VARCHAR","busy_ns":"BIGINT",
       "passes":[{"offset_ns":"BIGINT","duration_ns":"BIGINT","launches":[{"system":"VARCHAR","location":"VARCHAR","groups":"UBIGINT"}]}]}]') AS items FROM incoming
)
SELECT run_id, generate_subscripts(items,1) AS batch_id, unnest(items,recursive:=true) FROM parsed;
CREATE TABLE IF NOT EXISTS gpu_batches AS SELECT * EXCLUDE(passes) FROM batches LIMIT 0;
INSERT INTO gpu_batches SELECT * EXCLUDE(passes) FROM batches;
CREATE TEMP TABLE passes AS
SELECT run_id,batch_id,generate_subscripts(passes,1) AS pass_id, unnest(passes,recursive:=true) FROM batches;
CREATE TABLE IF NOT EXISTS gpu_passes AS
SELECT * EXCLUDE(launches), len(launches) AS launch_count FROM passes LIMIT 0;
INSERT INTO gpu_passes SELECT * EXCLUDE(launches), len(launches) FROM passes;
CREATE TABLE IF NOT EXISTS gpu_launches (
    run_id BIGINT, batch_id BIGINT, pass_id BIGINT, launch_id BIGINT,
    system VARCHAR, location VARCHAR, groups UBIGINT
);
INSERT INTO gpu_launches
SELECT run_id,batch_id,pass_id,generate_subscripts(launches,1),unnest(launches,recursive:=true) FROM passes;

CREATE OR REPLACE VIEW gpu_work AS
SELECT run_id, count(*) AS operations, count(groups) AS counted_dispatches,
    count(*) FILTER (groups IS NOT NULL AND system = 'unnamed launch') AS unnamed_dispatches,
    count(*) FILTER (groups IS NULL AND system = 'write') AS writes,
    count(*) FILTER (groups IS NULL AND system = 'copy') AS copies,
    count(*) FILTER (groups IS NULL AND system NOT IN ('write', 'copy')) AS uncounted_dispatches,
    sum(groups) AS known_workgroups
FROM gpu_launches GROUP BY run_id;

CREATE OR REPLACE VIEW gpu_time AS
WITH boundaries AS (
    SELECT run_id, offset_ns AS t, 1 AS delta, (launch_count > 1)::INTEGER AS shared FROM gpu_passes
    UNION ALL
    SELECT run_id, offset_ns + duration_ns, -1, -(launch_count > 1)::INTEGER FROM gpu_passes
), changes AS (
    SELECT run_id,t,sum(delta) AS delta,sum(shared) AS shared FROM boundaries GROUP BY run_id,t
), slices AS (
    SELECT run_id, lead(t) OVER times - t AS ns, sum(delta) OVER times AS active, sum(shared) OVER times AS shared
    FROM changes WINDOW times AS (PARTITION BY run_id ORDER BY t)
), totals AS (
    SELECT run_id,
        sum(ns) FILTER (active = 1 AND shared = 0) AS single_ns,
        sum(ns) FILTER (active = 1 AND shared = 1) AS shared_ns,
        sum(ns) FILTER (active > 1) AS overlap_ns
    FROM slices GROUP BY run_id
)
SELECT run_id, elapsed_ns, busy_ns,
    coalesce(single_ns,0) AS single_pass_ns, coalesce(shared_ns,0) AS shared_pass_ns,
    coalesce(overlap_ns,0) AS concurrent_ns,
    busy_ns - single_pass_ns - shared_pass_ns - concurrent_ns AS bridged_ns, idle_ns
FROM profiles LEFT JOIN totals USING(run_id);

CREATE TABLE IF NOT EXISTS gpu_lanes (
    run_id BIGINT, tag UBIGINT, system VARCHAR, location VARCHAR, shader VARCHAR,
    width UBIGINT, line UBIGINT, lines UBIGINT, kind VARCHAR, logs UBIGINT,
    active UBIGINT, visits UBIGINT
);
INSERT INTO gpu_lanes
SELECT run_id, unnest(json_transform_strict(payload->'lanes',
    '[{"tag":"UBIGINT","system":"VARCHAR","location":"VARCHAR","shader":"VARCHAR",
       "width":"UBIGINT","line":"UBIGINT","lines":"UBIGINT","kind":"VARCHAR",
       "logs":"UBIGINT","active":"UBIGINT","visits":"UBIGINT"}]'), recursive:=true)
FROM incoming;

CREATE TABLE IF NOT EXISTS gpu_calculations (
    run_id BIGINT, tag UBIGINT, system VARCHAR, shader VARCHAR, line UBIGINT, kind VARCHAR,
    active UBIGINT, reached UBIGINT, first_trip UBIGINT, second_trip UBIGINT,
    divisions UBIGINT, statements UBIGINT
);
INSERT INTO gpu_calculations
SELECT run_id, unnest(json_transform_strict(payload->'lanes',
    '[{"tag":"UBIGINT","system":"VARCHAR","shader":"VARCHAR","line":"UBIGINT","kind":"VARCHAR",
       "active":"UBIGINT","reached":"UBIGINT","first":"UBIGINT","second":"UBIGINT",
       "divisions":"UBIGINT","statements":"UBIGINT"}]'), recursive:=true)
FROM incoming;

CREATE OR REPLACE VIEW calculation_costs AS
SELECT run_id,system,shader,line,kind,count(*) AS launches,
    sum(reached) AS evaluations, sum(active) AS lane_visits,
    sum(reached-first_trip) AS empty_loops, sum(first_trip-second_trip) AS single_loops,
    sum(second_trip) AS longer_loops, sum(CASE WHEN kind='if' THEN reached-active END) AS rejected,
    sum(active*divisions) AS division_sites_visited, sum(active*statements) AS statement_sites_visited
FROM gpu_calculations GROUP BY ALL;

CREATE OR REPLACE VIEW gpu_lane_sites AS
SELECT run_id, system, shader, line, kind, lines, logs, width, count(*) AS launches,
       sum(active) AS lane_visits, sum(visits) AS group_visits,
       100.0 * sum(active) / nullif(sum(visits * width), 0) AS active_percent
FROM gpu_lanes GROUP BY ALL;

CREATE TABLE IF NOT EXISTS incremental_work (
    run_id BIGINT, decision BIGINT, day UBIGINT, subject VARCHAR, system VARCHAR, unit VARCHAR, action VARCHAR,
    reason VARCHAR, population UBIGINT, range_start UBIGINT, selected UBIGINT, visited UBIGINT, avoided UBIGINT
);
INSERT INTO incremental_work
WITH parsed AS (
    SELECT run_id,json_transform_strict(payload->'incremental',
        '[{"day":"UBIGINT","subject":"VARCHAR","system":"VARCHAR","unit":"VARCHAR","action":"VARCHAR","reason":"VARCHAR","population":"UBIGINT","range_start":"UBIGINT","selected":"UBIGINT","visited":"UBIGINT"}]') AS entries
    FROM incoming
), decisions AS (
    SELECT run_id,generate_subscripts(entries,1) AS decision,unnest(entries,recursive:=true) FROM parsed
)
SELECT *,population - visited FROM decisions;

CREATE OR REPLACE VIEW incremental_costs AS
WITH totals AS (
    SELECT run_id, system, unit, count(*) AS decisions, countif(action='hit') AS hits,
        countif(action='rebuild') AS rebuilds, sum(population) AS population,
        sum(visited) AS visited, sum(avoided) AS avoided
    FROM incremental_work GROUP BY ALL
)
SELECT totals.*, launches, busy_ns, exclusive_ns FROM totals LEFT JOIN gpu_systems USING(run_id,system);
