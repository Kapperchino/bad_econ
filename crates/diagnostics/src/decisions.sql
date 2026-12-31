CREATE TABLE IF NOT EXISTS homes AS SELECT *, getvariable('run_id') AS run_id FROM read_parquet('homes-*.parquet') LIMIT 0;
INSERT INTO homes BY NAME SELECT *, getvariable('run_id') AS run_id FROM read_parquet('homes-*.parquet');
CREATE TABLE IF NOT EXISTS firms AS SELECT *, getvariable('run_id') AS run_id FROM read_parquet('firms-*.parquet') LIMIT 0;
INSERT INTO firms BY NAME SELECT *, getvariable('run_id') AS run_id FROM read_parquet('firms-*.parquet');
CREATE TABLE IF NOT EXISTS firm_days AS SELECT *, getvariable('run_id') AS run_id FROM read_parquet('firm_days-*.parquet') LIMIT 0;
INSERT INTO firm_days BY NAME SELECT *, getvariable('run_id') AS run_id FROM read_parquet('firm_days-*.parquet');
CREATE TABLE IF NOT EXISTS people AS SELECT *, getvariable('run_id') AS run_id FROM read_parquet('people-*.parquet') LIMIT 0;
INSERT INTO people BY NAME SELECT *, getvariable('run_id') AS run_id FROM read_parquet('people-*.parquet');
CREATE TABLE IF NOT EXISTS decisions AS SELECT *, getvariable('run_id') AS run_id FROM read_parquet('decisions-*.parquet') LIMIT 0;
INSERT INTO decisions BY NAME SELECT *, getvariable('run_id') AS run_id FROM read_parquet('decisions-*.parquet');

CREATE OR REPLACE MACRO kind_of_work(good, model) AS CASE
    WHEN good IS NULL THEN 'none'
    WHEN model = 2 THEN 'store'
    WHEN model = 1 THEN 'dealer'
    WHEN good IN (1, 7, 14, 15) THEN 'farm'
    WHEN good IN (17, 18, 20) THEN 'building, housing, rail'
    WHEN good IN (2, 3) THEN 'mill, bakery'
    WHEN good IN (8, 9, 10, 21) THEN 'textiles'
    ELSE 'industry'
END;

CREATE OR REPLACE VIEW person_days AS
SELECT
    p.*,
    p.cash / greatest(p.bread_price, 1) AS food_days,
    CASE
        WHEN p.cash <= 1 THEN 0
        WHEN food_days < 1 THEN 1
        WHEN food_days < 6 THEN 2
        WHEN food_days < 14 THEN 3
        WHEN food_days < 30 THEN 4
        WHEN food_days < 60 THEN 5
        WHEN food_days < 150 THEN 6
        WHEN food_days < 1000 THEN 7
        ELSE 8
    END AS money_band,
    h.district,
    f.good * 4 + f.model AS trade,
    kind_of_work(f.good, f.model) AS work,
    d.staff,
    d.capacity,
    d.cash AS employer_cash,
    d.union_members AS employer_union
FROM people p
JOIN homes h USING (run_id, seed, person)
LEFT JOIN firms f ON f.run_id = p.run_id AND f.seed = p.seed AND f.firm = p.employer - 1
LEFT JOIN firm_days d ON d.run_id = p.run_id AND d.seed = p.seed AND d.firm = p.employer - 1 AND d.day = p.day;

CREATE TEMP TABLE new_moves AS
WITH nights AS (
    SELECT
        d.*,
        f.good,
        f.model,
        f.owner,
        f.ambition,
        f.district,
        f.good * 4 + f.model AS trade,
        lag(d.status) OVER days AS last_status,
        lag(d.staff) OVER days AS last_staff,
        lag(d.capacity) OVER days AS last_capacity,
        lag(d.cash) OVER days AS last_cash,
        lag(d.costs) OVER days AS last_costs,
        lag(d.demand) OVER days AS last_demand,
        lag(d.sold) OVER days AS last_sold,
        lag(d.price) OVER days AS last_price,
        lag(d.wage) OVER days AS last_wage,
        lag(d.idle_days) OVER days AS last_idle_days,
        lag(d.planned_growth) OVER days AS last_growth
    FROM firm_days d
    JOIN firms f USING (run_id, seed, firm)
    WHERE d.run_id = getvariable('run_id')
    WINDOW days AS (PARTITION BY d.run_id, d.seed, d.firm ORDER BY d.day)
)
SELECT
    *,
    staff > 0 AS worked,
    staff > last_staff AS hired,
    staff < last_staff AS laid_off,
    sold > 0 AS sold_goods,
    turned_away > 0 AS turned_buyers_away,
    bought > 0 AS bought_inputs,
    price > last_price AS raised_price,
    price < last_price AS cut_price,
    wage > last_wage AS raised_wage,
    planned_growth > last_growth AS ordered_building,
    last_status = 1 AND status = 2 AS stopped,
    status >= 3 AS closed_down
FROM nights
WHERE last_status < 3;

CREATE TABLE IF NOT EXISTS firm_moves AS FROM new_moves LIMIT 0;
INSERT INTO firm_moves BY NAME FROM new_moves;

CREATE OR REPLACE VIEW firm_decisions AS
SELECT run_id, seed, day, firm, decision
FROM (
    UNPIVOT firm_moves
    ON worked, hired, laid_off, sold_goods, turned_buyers_away, bought_inputs, raised_price,
        cut_price, raised_wage, ordered_building, stopped, closed_down
    INTO NAME decision VALUE happened
)
WHERE happened;

CREATE OR REPLACE MACRO shared_by(attribute) AS TABLE
WITH classes AS (
    SELECT run_id, seed, day AS since, person, hash(attribute) AS class
    FROM person_days
    WHERE day % 20 = 0
),
sizes AS (SELECT run_id, seed, since, class, count(*) AS people FROM classes GROUP BY ALL),
acts AS (
    SELECT d.run_id, d.seed, d.day, c.since, d.decision, c.class, count(*) AS acting
    FROM decisions d
    JOIN classes c ON c.run_id = d.run_id AND c.seed = d.seed AND c.person = d.person AND c.since = (d.day - 1) // 20 * 20
    WHERE (d.day - 1) % 20 < 5
    GROUP BY ALL
),
days AS (
    SELECT run_id, seed, since, day, decision, sum(acting) AS acting, sum(acting * acting / people) AS alike
    FROM acts JOIN sizes USING (run_id, seed, since, class)
    GROUP BY ALL
),
worlds AS (SELECT run_id, seed, since, sum(people) AS people, count(*) AS classes FROM sizes GROUP BY ALL)
SELECT
    run_id, decision,
    round(100 * (1 - sum((acting - alike) * people / (people - classes))
        / sum((acting - acting * acting / people) * people / (people - 1))), 1) AS percent_shared,
    round(avg(classes)) AS classes
FROM days JOIN worlds USING (run_id, seed, since)
GROUP BY run_id, decision
ORDER BY percent_shared DESC;

CREATE OR REPLACE MACRO firms_shared_by(attribute) AS TABLE
WITH classes AS (SELECT run_id, seed, day, firm, hash(attribute) AS class FROM firm_moves WHERE day > 20),
sizes AS (SELECT run_id, seed, day, class, count(*) AS firms FROM classes GROUP BY ALL),
acts AS (
    SELECT run_id, seed, day, decision, class, count(*) AS acting
    FROM firm_decisions JOIN classes USING (run_id, seed, day, firm)
    GROUP BY ALL
),
days AS (
    SELECT run_id, seed, day, decision, sum(acting) AS acting, sum(acting * acting / firms) AS alike
    FROM acts JOIN sizes USING (run_id, seed, day, class)
    GROUP BY ALL
),
worlds AS (SELECT run_id, seed, day, sum(firms) AS firms, count(*) AS classes FROM sizes GROUP BY ALL)
SELECT
    run_id, decision,
    round(100 * (1 - sum((acting - alike) * firms / (firms - classes))
        / nullif(sum((acting - acting * acting / firms) * firms / (firms - 1)), 0)), 1)
        AS percent_shared,
    round(avg(classes)) AS classes
FROM days JOIN worlds USING (run_id, seed, day)
WHERE firms > classes
GROUP BY run_id, decision
ORDER BY percent_shared DESC;
