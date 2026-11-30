import argparse
import csv
import json
import os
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


def main():
    parser = argparse.ArgumentParser(description="Compare GPU input-market profiles at selected simulation days.")
    parser.add_argument("--people", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--days", default="10,100,500,1000")
    parser.add_argument("--binary", type=Path, default=Path("target/release/bad_econ"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    days = sorted(set(int(day) for day in args.days.split(",")))
    if not days or min(days) < 1:
        parser.error("profile days must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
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
            for record in summarize(log, mode, days):
                if writer is None:
                    writer = csv.DictWriter(summary, fieldnames=record.keys())
                    writer.writeheader()
                writer.writerow(record)
            summary.flush()


if __name__ == "__main__":
    main()
