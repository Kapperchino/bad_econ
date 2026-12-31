CREATE TABLE IF NOT EXISTS run_samples (run_id BIGINT, stream VARCHAR, day UBIGINT, sample JSON);
INSERT INTO run_samples
SELECT getvariable('run_id'),parse_filename(filename,true),json->>'day',json
FROM read_json_objects('*.jsonl', format='newline_delimited', filename=true, maximum_object_size=268435456);
