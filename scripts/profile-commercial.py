import argparse
import csv
import json
import os
import statistics
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path


MAINTENANCE = {
    "IndexCount", "BuildSupplierIndex", "Index", "ListInputOffers", "IndexLocalShops",
    "IndexStapleShops", "ResetExchangeQuotes", "BuildExchangeQuotes", "LocateBrokerCustomers",
    "ShareExchangeListings", "ForwardExchangeListings", "ExtendExchangeListings",
}
ALLOCATION = {"AllocateSelected", "AllocateRetries"}


def summarize(log, mode, days):
    totals = defaultdict(Counter)
    day = None
    retry_counts = {}
    for line in log.read_text().splitlines():
        words = line.split()
        if words[:2] == ["GPU", "COMMERCIAL"] and words[2].startswith("day="):
            day = int(words[2][4:])
        if words[:1] in (["COMMERCIAL"], ["FULFILLMENT"]):
            counts = {key: int(value) for key, value in (w.split("=") for w in words[3:])}
            maximum = counts.pop("max_retry_group", 0)
            totals[day]["max_retry_group"] = max(totals[day]["max_retry_group"], maximum)
            totals[day].update(counts)
            if "retries" in counts:
                retry_counts[day, words[1], words[2]] = counts["retries"]
        if words[:1] == ["GPU"]:
            family = words[1]
            if words[-1] == "unmeasured":
                totals[day]["unmeasured_stages"] += 1
            else:
                stage = words[-3].strip('"')
                duration = float(words[-1])
                if words[-2] != "device":
                    raise ValueError(f"Expected GPU timestamps: {line}")
                if family == "COMMERCIAL" or stage in MAINTENANCE:
                    bucket = "maintenance_ms"
                elif stage in {"SortOrderTiles", "MergeOrderTiles"}:
                    bucket = "settlement_ms"
                elif family in {"SEARCH", "RETRY_SEARCH"} or stage in ALLOCATION:
                    bucket = "search_ms"
                else:
                    bucket = "settlement_ms"
                totals[day][bucket] += duration
                if stage == "AllocateRetries":
                    totals[day]["retry_allocation_ms"] += duration
                if stage == "AllocateRetries" and retry_counts[day, words[2], words[3]] == 0:
                    totals[day]["empty_retry_rounds"] += 1
                    totals[day]["empty_retry_allocation_ms"] += duration
    for day in days:
        c = totals[day]
        if "fulfilled" not in c:
            raise ValueError(f"Missing fulfilled-order measurement for {mode} on day {day}")
        search = c["maintenance_ms"] + c["search_ms"]
        def ratio(n, d):
            return round(n / d, 6) if d else None
        yield dict(
            mode=mode, day=day, constructed=c["constructed"], fulfilled=c["fulfilled"],
            maintenance_ms=round(c["maintenance_ms"], 3), search_ms=round(c["search_ms"], 3),
            settlement_ms=round(c["settlement_ms"], 3),
            input_pipeline_ms=round(search + c["settlement_ms"], 3),
            search_and_maintenance_us_per_fill=ratio(1000 * search, c["fulfilled"]),
            unmeasured_stages=c["unmeasured_stages"], retries=c["retries"],
            retry_requests=c["retry_requests"], retry_groups=c["retry_groups"],
            max_retry_group=c["max_retry_group"], retry_groups_ge256=c["retry_groups_ge256"],
            retry_requests_ge256=c["retry_requests_ge256"], retry_allocation_ms=round(c["retry_allocation_ms"], 3),
            empty_retry_rounds=c["empty_retry_rounds"],
            empty_retry_allocation_ms=round(c["empty_retry_allocation_ms"], 3),
            seller_authorized_orders=c["seller_authorized_orders"],
            seller_rejected_orders=c["seller_rejected_orders"],
            seller_rejection_fraction=ratio(c["seller_rejected_orders"], c["seller_authorized_orders"]),
            seller_authorized_units=c["seller_authorized_units"],
            seller_rejected_units=c["seller_rejected_units"],
            stock_rejections=c["stock_rejections"], freight_funds_rejections=c["freight_funds_rejections"],
            gross_allocated_units=c["gross_allocated_units"], early_released_units=c["early_released_units"],
            publish_released_units=c["publish_released_units"],
            publish_release_fraction=ratio(c["publish_released_units"], c["gross_allocated_units"]),
        )


def record_run(report, destination):
    result, = json.loads(report.read_text())
    fields = ["device", "workgroup", "people", "firms", "scenario_hash", "starting_day",
              "warmup_days", "days", "state_hash_version", "final_state_hash"]
    destination.write_text(json.dumps({key: result[key] for key in fields}, indent=2) + "\n")


def frozen(args, day):
    log = args.output / "frozen.log"
    env = dict(os.environ, BAD_ECON_PROFILE_FROZEN="1", BAD_ECON_PROFILE_DAY=str(day))
    with tempfile.TemporaryDirectory() as temp, log.open("w") as stderr:
        subprocess.run([
            args.binary, "benchmark", "--restore", args.frozen_checkpoint, "--warmup", "0",
            "--days", "1", "--output", str(Path(temp) / "run.json"),
        ], env=env, stderr=stderr, check=True)
        record_run(Path(temp) / "run.json", args.output / "frozen-run.json")
    timings = defaultdict(lambda: defaultdict(dict))
    for line in log.read_text().splitlines():
        words = line.split()
        if words[:1] == ["FROZEN"]:
            sample = dict(token.split("=") for token in words[1:])
            key = int(sample["day"]), sample["market"], int(sample["round"])
            timings[key][sample["stage"]][int(sample["trial"])] = int(sample["ns"])
    if not timings:
        raise ValueError("No frozen search rounds. Select the first day after a commercial checkpoint.")
    with (args.output / "frozen.csv").open("w", newline="") as summary:
        writer = csv.writer(summary)
        writer.writerow(["day", "market", "round", "search", "pairs", "cached_median_us", "uncached_median_us"])
        for key, stages in timings.items():
            for indexed, scanned in [("RequestBroker", "ScanBrokerRelationships"), ("DiscoverBrokers", "ScanRegionalBrokers")]:
                cached, uncached = stages[indexed], stages[scanned]
                if cached.keys() != uncached.keys() or len(cached) != 4:
                    raise ValueError(f"Incomplete paired timings at {key} for {indexed}")
                writer.writerow([*key, indexed, len(cached),
                                 statistics.median(cached.values()) / 1000,
                                 statistics.median(uncached.values()) / 1000])


def main():
    parser = argparse.ArgumentParser(description="Compare GPU input-market profiles at selected simulation days.")
    parser.add_argument("--people", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--days", default="10,100,500,1000")
    parser.add_argument("--binary", type=Path, default=Path("target/release/bad_econ"))
    parser.add_argument("--frozen-checkpoint", type=Path, help="Replay cached and uncached broker searches on the first day after this checkpoint.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    days = sorted(set(int(day) for day in args.days.split(",")))
    if not days or min(days) < 1:
        parser.error("profile days must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.frozen_checkpoint is None:
        longitudinal(args, days)
    elif len(days) == 1:
        frozen(args, days[0])
    else:
        parser.error("--frozen-checkpoint requires one --days value, the first day after the checkpoint")


def longitudinal(args, days):
    scenario = json.loads(subprocess.check_output([
        args.binary, "scenario", "--people", str(args.people), "--seed", str(args.seed)
    ]))
    env = dict(os.environ, BAD_ECON_PROFILE_DAY=",".join(map(str, days)), BAD_ECON_PROFILE_COMMERCIAL="1")
    with tempfile.TemporaryDirectory() as temp, (args.output / "comparison.csv").open("w", newline="") as summary:
        writer = None
        for mode in ["enabled", "disabled"]:
            scenario["commercial_networks"] = mode
            config = Path(temp) / "scenario.json"
            config.write_text(json.dumps(scenario))
            log = args.output / f"{mode}.log"
            with log.open("w") as stderr:
                subprocess.run([
                    args.binary, "benchmark", "--scenario", config, "--warmup", "0",
                    "--days", str(max(days)), "--output", str(Path(temp) / "benchmark.json"),
                ], env=env, stderr=stderr, check=True)
            record_run(Path(temp) / "benchmark.json", args.output / f"{mode}-run.json")
            for record in summarize(log, mode, days):
                if writer is None:
                    writer = csv.DictWriter(summary, fieldnames=record.keys())
                    writer.writeheader()
                writer.writerow(record)
            summary.flush()


if __name__ == "__main__":
    main()
