CREATE TABLE IF NOT EXISTS compiler_folds (run_id BIGINT, optimization VARCHAR, rewrites UBIGINT);
INSERT INTO compiler_folds
SELECT run_id,fold.key,fold.value::UBIGINT FROM incoming,json_each(payload->'compiler_counts') fold;

CREATE TEMP TABLE compiler_sources AS
WITH parsed AS (
    SELECT run_id, json_transform_strict(payload->'sources',
        '[{"name":"VARCHAR","definition":"VARCHAR","lines":"JSON","reads":["VARCHAR"],"writes":["VARCHAR"],
           "peak_location":"VARCHAR","live_origins":"JSON",
           "local_array_words":"UBIGINT","peak_value_words":"UBIGINT",
           "functions":[{"name":"VARCHAR","result":"VARCHAR","blocks":"UBIGINT","definitions":"UBIGINT",
              "merges":"UBIGINT","uses":"UBIGINT","peak_live":"UBIGINT","escapes":"UBIGINT","aliases":"UBIGINT",
              "peak_words":"UBIGINT","optimizations":["VARCHAR"],"resolved":["VARCHAR"],"calls":["VARCHAR"],"effects":["VARCHAR"],"inputs":["VARCHAR"],"outputs":["VARCHAR"],
              "conflicts":["VARCHAR"],"ranges":["VARCHAR"],"collections":["VARCHAR"],"boundaries":["VARCHAR"]}]}]') AS items
    FROM incoming
)
SELECT run_id,generate_subscripts(items,1) AS variant,unnest(items,recursive:=true) FROM parsed;

CREATE TABLE IF NOT EXISTS compiler_storage (
    run_id BIGINT, variant BIGINT, system VARCHAR, local_array_words UBIGINT, peak_value_words UBIGINT
);
INSERT INTO compiler_storage
SELECT run_id,variant,name,local_array_words,peak_value_words FROM compiler_sources;

CREATE TABLE IF NOT EXISTS compiler_live_values (
    run_id BIGINT, variant BIGINT, system VARCHAR, peak_location VARCHAR, origin VARCHAR, words UBIGINT
);
INSERT INTO compiler_live_values
SELECT run_id,variant,name,peak_location,source.key,source.value::UBIGINT
FROM compiler_sources,json_each(live_origins) source;

CREATE TABLE IF NOT EXISTS compiler_functions AS
SELECT run_id,variant,name AS system,definition,entry.name AS function_name,entry.* EXCLUDE(name,peak_words,optimizations,resolved)
FROM (SELECT run_id,variant,name,definition,unnest(functions) AS entry FROM compiler_sources) LIMIT 0;
INSERT INTO compiler_functions
SELECT run_id,variant,name,definition,entry.name,entry.* EXCLUDE(name,peak_words,optimizations,resolved)
FROM (SELECT run_id,variant,name,definition,unnest(functions) AS entry FROM compiler_sources);

CREATE TABLE IF NOT EXISTS compiler_plans (
    run_id BIGINT, variant BIGINT, system VARCHAR, function_name VARCHAR, peak_words UBIGINT, optimizations VARCHAR[], resolved VARCHAR[]
);
INSERT INTO compiler_plans
SELECT run_id,variant,name,entry.name,entry.peak_words,entry.optimizations,entry.resolved
FROM (SELECT run_id,variant,name,definition,unnest(functions) AS entry FROM compiler_sources);

CREATE OR REPLACE VIEW compiler_effects AS
SELECT run_id,variant,system,function_name,unnest(effects) AS effect FROM compiler_functions;

CREATE TABLE IF NOT EXISTS compiler_columns (
    run_id BIGINT, variant BIGINT, system VARCHAR, access VARCHAR, column_name VARCHAR
);
INSERT INTO compiler_columns
SELECT run_id,variant,name,'read',unnest(reads) FROM compiler_sources
UNION ALL
SELECT run_id,variant,name,'write',unnest(writes) FROM compiler_sources;

CREATE OR REPLACE VIEW compiler_dependencies AS
SELECT w.run_id, w.column_name, w.variant AS writer_variant, w.system AS writer,
       r.variant AS reader_variant, r.system AS reader
FROM compiler_columns w JOIN compiler_columns r USING(run_id,column_name)
WHERE w.access = 'write' AND r.access = 'read';

CREATE TABLE IF NOT EXISTS source_lines (
    run_id BIGINT, variant BIGINT, system VARCHAR, definition VARCHAR, location VARCHAR,
    operations UBIGINT, global_loads UBIGINT, global_stores UBIGINT, blocks UBIGINT
);
INSERT INTO source_lines
WITH sites AS (
    SELECT run_id,variant,name,definition,unnest(map_entries(lines::MAP(VARCHAR,
        STRUCT(operations UBIGINT,global_loads UBIGINT,global_stores UBIGINT,blocks UBIGINT)))) AS site
    FROM compiler_sources
)
SELECT run_id,variant,name,definition,site.key,site.value.operations,site.value.global_loads,site.value.global_stores,site.value.blocks FROM sites;
