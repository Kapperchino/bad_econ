CREATE TABLE IF NOT EXISTS schedule_lines (run_id BIGINT,line BIGINT,description VARCHAR);
INSERT INTO schedule_lines
SELECT run_id,e.key::BIGINT+1,e.value->>'$' FROM incoming,json_each(payload->'schedule') e;

CREATE TABLE IF NOT EXISTS run_phases (
    run_id BIGINT, day UBIGINT,phase VARCHAR,milliseconds DOUBLE,events UBIGINT,frontier_depth UBIGINT
);
INSERT INTO run_phases
SELECT run_id,payload->>'$.snapshot.day',unnest(json_transform(payload->'last_day_phases',
    '[{"phase":"VARCHAR","milliseconds":"DOUBLE","events":"UBIGINT","frontier_depth":"UBIGINT"}]'),recursive:=true)
FROM incoming;
