CREATE TABLE IF NOT EXISTS timeline_events (
    run_id BIGINT, event_id BIGINT, pid INTEGER, tid INTEGER, name VARCHAR, ph VARCHAR,
    offset_ns BIGINT, duration_ns BIGINT, args JSON
);
INSERT INTO timeline_events
WITH parsed AS (
    SELECT json_transform_strict(payload, '{"traceEvents":[{"pid":"INTEGER","tid":"INTEGER","name":"VARCHAR","ph":"VARCHAR","ts":"DOUBLE","dur":"DOUBLE","args":"JSON"}]}').traceEvents AS events
    FROM trace_data
), items AS (SELECT generate_subscripts(events,1) AS id, unnest(events) AS e FROM parsed)
SELECT getvariable('run_id'), id, e.pid, e.tid, e.name, e.ph,
    round(e.ts * 1000)::BIGINT, round(e.dur * 1000)::BIGINT, e.args FROM items;
CREATE OR REPLACE VIEW timeline AS
WITH tracks AS (
    SELECT run_id,pid,tid,args->>'name' AS track FROM timeline_events WHERE ph='M' AND name='thread_name'
)
SELECT e.*, track FROM timeline_events e LEFT JOIN tracks USING (run_id,pid,tid) WHERE e.ph <> 'M';
