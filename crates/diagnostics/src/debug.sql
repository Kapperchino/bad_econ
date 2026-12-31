CREATE TABLE IF NOT EXISTS recordings (run_id BIGINT PRIMARY KEY, outcome VARCHAR NOT NULL, failure VARCHAR);
INSERT INTO recordings
SELECT run_id,CASE WHEN json_type(payload->'outcome')='OBJECT' THEN 'Failed' ELSE payload->>'outcome' END,
    payload->>'$.outcome.Failed' FROM incoming;

CREATE TABLE IF NOT EXISTS debug_events (
    run_id BIGINT, event_id BIGINT, day UINTEGER, phase VARCHAR, stage VARCHAR,
    offset_ns BIGINT, duration_ns BIGINT, event VARCHAR, system VARCHAR, serving VARCHAR,
    groups UBIGINT, device_ns BIGINT, bytes UBIGINT, cell VARCHAR, "before" VARCHAR,
    "after" VARCHAR, fault VARCHAR, message VARCHAR, details JSON
);
INSERT INTO debug_events
WITH parsed AS (
    SELECT run_id,json_transform_strict(payload->'entries',
    '[{"day":"UINTEGER","phase":"VARCHAR","stage":"VARCHAR","began":{"secs":"BIGINT","nanos":"BIGINT"},
       "took":{"secs":"BIGINT","nanos":"BIGINT"},"event":"JSON"}]') AS items FROM incoming
), entries AS (
    SELECT run_id,generate_subscripts(items,1) AS event_id, unnest(items) AS e FROM parsed
), decoded AS (
    SELECT *, CASE WHEN json_type(e.event)='OBJECT' THEN json_keys(e.event)[1] ELSE e.event->>'$' END AS kind FROM entries
), events AS (
    SELECT *, e.event->kind AS d FROM decoded
)
SELECT run_id,event_id,e.day,e.phase,e.stage,e.began.secs*1000000000+e.began.nanos,
    e.took.secs*1000000000+e.took.nanos,kind,d->>'$.by.system',d->>'$.by.serving',d->>'groups',
    (d->>'$.device.secs')::BIGINT*1000000000+(d->>'$.device.nanos')::BIGINT,
    d->>'bytes',d->>'cell',d->>'before',d->>'after',d->>'fault',d->>'message',d
FROM events;
CREATE OR REPLACE VIEW debug_faults AS
SELECT run_id,event_id,day,phase,stage,system,event,fault,message,
    (details->>'$.witnesses.first')::UBIGINT AS first_row,
    (details->>'$.witnesses.count')::UBIGINT AS occurrences,
    details->'witnesses' AS witnesses, details->>'quantity' AS quantity, "before","after"
FROM debug_events WHERE event IN ('Raised','Failed','Lost','Unbalanced','Rewound');
CREATE OR REPLACE VIEW debug_writes AS
SELECT run_id,event_id,day,phase,stage,system, entry.key AS cell,entry.value::UBIGINT AS fingerprint
FROM debug_events, json_each(details->'contents') AS entry WHERE event='Wrote';
