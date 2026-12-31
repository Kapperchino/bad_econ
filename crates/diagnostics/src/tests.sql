CREATE TEMP TABLE shards AS
SELECT run_id, unnest(json_transform_strict(payload,
    '[{"shard":"BIGINT","output":"VARCHAR","tests":[{"name":"VARCHAR","status":"VARCHAR","seconds":"DOUBLE"}],
    "printed":[{"name":"VARCHAR","text":"VARCHAR"}]}]'),recursive:=true) FROM incoming;
CREATE TABLE IF NOT EXISTS test_logs (run_id BIGINT, shard BIGINT, output VARCHAR);
INSERT INTO test_logs SELECT run_id,shard,output FROM shards;
CREATE TABLE IF NOT EXISTS test_timings (run_id BIGINT, shard BIGINT, name VARCHAR, status VARCHAR, seconds DOUBLE);
INSERT INTO test_timings SELECT run_id,shard,unnest(tests,recursive:=true) FROM shards;
CREATE TABLE IF NOT EXISTS test_output (run_id BIGINT, shard BIGINT, name VARCHAR, text VARCHAR);
INSERT INTO test_output SELECT run_id,shard,unnest(printed,recursive:=true) FROM shards;
