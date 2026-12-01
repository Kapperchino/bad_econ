import argparse
import csv
import json
import math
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
NETWORK_MODES = ("enabled", "relationships", "information", "disabled")


def summarize(log, mode, days):
    totals = defaultdict(Counter)
    day = None
    retry_counts = {}
    seller_retries = set()
    for line in log.read_text().splitlines():
        words = line.split()
        if words[:2] == ["GPU", "COMMERCIAL"] and words[2].startswith("day="):
            day = int(words[2][4:])
        if words[:1] in (["COMMERCIAL"], ["FULFILLMENT"]):
            counts = {key: int(value) for key, value in (w.split("=") for w in words[3:])}
            for key in ["max_retry_group", "max_initial_group"]:
                totals[day][key] = max(totals[day][key], counts.pop(key, 0))
            totals[day].update(counts)
            if counts.get("seller_retry_buyers", 0):
                seller_retries.add((day, words[1], int(words[2]) + 1))
            if "fulfilled" in counts and (day, words[1], int(words[2])) in seller_retries:
                totals[day]["seller_retry_fills"] += counts["fulfilled"]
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
                if stage == "AllocateSelected":
                    totals[day]["initial_allocation_ms"] += duration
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
        yield dict(
            mode=mode, day=day, constructed=c["constructed"], fulfilled=c["fulfilled"],
            known_fills=c["known"], discoveries=c["discovery"], listings_evaluated=c["listings"],
            referral_passes=c["referral_passes"], referral_rebuilds=c["referral_rebuilds"],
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
            seller_retry_buyers=c["seller_retry_buyers"], seller_retry_fills=c["seller_retry_fills"],
            partial_orders=c["seller_partial_orders"], physical_shortfalls=c["physical_shortfalls"],
            handling_shortfalls=c["handling_shortfalls"], brokerage_displacements=c["brokerage_displacements"],
            protected_stock_shortfalls=c["protected_stock_shortfalls"], initial_groups=c["initial_groups"],
            max_initial_group=c["max_initial_group"], initial_groups_gt32=c["initial_groups_gt32"],
            initial_allocation_ms=round(c["initial_allocation_ms"], 3),
            stock_rejections=c["stock_rejections"], freight_funds_rejections=c["freight_funds_rejections"],
            gross_allocated_units=c["gross_allocated_units"], early_released_units=c["early_released_units"],
            publish_released_units=c["publish_released_units"],
            publish_release_fraction=ratio(c["publish_released_units"], c["gross_allocated_units"]),
        )


def ratio(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else None


def economic_metrics(log, mode):
    goods = defaultdict(Counter)
    days = defaultdict(Counter)
    followups = set()
    producer = Counter()
    day = None
    for line in log.read_text().splitlines():
        words = line.split()
        if words[:1] in (["OUTPUT"], ["INPUT_LIMIT"], ["PROCUREMENT"]):
            values = dict(token.split("=", 1) for token in words[1:])
            key = int(values.pop("day")), values.pop("good")
            goods[key].update({k: int(v) for k, v in values.items()})
        elif words[:2] == ["GPU", "COMMERCIAL"] and words[2].startswith("day="):
            day = int(words[2][4:])
            if words[3] == "ProducerOrders":
                if words[-1] == "unmeasured":
                    producer["unmeasured"] += 1
                else:
                    producer["maintenance_ms"] += float(words[-1])
                    producer["gpu_ms"] += float(words[-1])
            elif words[-1] != "unmeasured":
                days[day]["common_maintenance_ms"] += float(words[-1])
        elif words[:1] == ["FULFILLMENT"] and words[1].startswith("Input("):
            goods[day, words[1][6:-1]].update(producer)
            producer.clear()
        elif words[:1] == ["COMMERCIAL"]:
            counts = dict(token.split("=") for token in words[3:])
            if int(counts["seller_retry_buyers"]):
                followups.add((day, words[1], int(words[2]) + 1))
        elif words[:1] == ["GPU"] and words[2].startswith("Input("):
            good = words[2][6:-1]
            if words[-1] == "unmeasured":
                goods[day, good]["unmeasured"] += 1
            else:
                duration = float(words[-1])
                goods[day, good]["gpu_ms"] += duration
                if words[-3].strip('"') in MAINTENANCE or words[1] == "COMMERCIAL":
                    goods[day, good]["maintenance_ms"] += duration
                if (day, words[2], int(words[3])) in followups:
                    days[day]["followup_device_ms"] += duration
    if producer:
        raise ValueError("Producer order timing has no associated input market")
    rows = []
    for (day, good), c in sorted(goods.items()):
        procured = "demand" in c
        if "produced" not in c or "reference_price" not in c:
            raise ValueError(f"Missing measured production for {good} on day {day}")
        if c["shipped"] > c["demand"]:
            raise ValueError(f"Shipments exceed measured demand for {good} on day {day}")
        output = c["produced"] * c["reference_price"]
        days[day]["output_ticks"] += output
        rows.append(dict(mode=mode, day=day, good=good, input_market=int(procured),
                         demand_units=c["demand"], shipped_units=c["shipped"], fulfillment=ratio(c["shipped"], c["demand"]),
                         buyers=c["buyers"], fully_satisfied_buyers=c["satisfied"],
                         unmet_units=c["demand"] - c["shipped"], closing_supplier_stock=c["inventory"],
                         closing_sellable_stock=c["sellable"], physical_scarcity_lower_bound=c["physical_gap"],
                         stock_matched_alternative_units=c["alternative_units"], produced_units=c["produced"],
                         input_limited_planned_output=c["output_units"], reference_price=c["reference_price"],
                         constant_price_output=output, input_gpu_ms=round(c["gpu_ms"], 3), maintenance_ms=round(c["maintenance_ms"], 3),
                         input_gpu_us_per_shipped_unit=ratio(1000 * c["gpu_ms"], c["shipped"]) if not c["unmeasured"] else None))
    return rows, days


def execution_metrics(log):
    result = defaultdict(Counter)
    pending_reads = {}
    for line in log.read_text().splitlines():
        words = line.split()
        if words[:1] in (["RECOVERY_READ"], ["RECOVERY"], ["DAY_SPAN"]):
            fields = dict(w.split("=", 1) for w in words[1:])
            day = int(fields["day"])
            report = result[day]
            if words[0] == "RECOVERY_READ":
                if day in pending_reads:
                    raise ValueError(f"Unpaired retry-count readback on day {day}")
                pending_reads[day] = int(fields["ns"])
                report["readbacks"] += 1
                report["read_ns"] += pending_reads[day]
            elif words[0] == "RECOVERY":
                elapsed = pending_reads.pop(day)
                if int(fields["buyers"]):
                    report["followups"] += 1
                else:
                    report["empty_reads"] += 1
                    report["empty_read_ns"] += elapsed
                for name in ["follow_host_ns", "graph_records", "graph_replays", "primary_records", "primary_replays"]:
                    report[name] += int(fields[name])
            else:
                if fields["timing"] != "device":
                    raise ValueError(f"Expected day device timestamps: {line}")
                report["span_ns"] = int(fields["ns"])
                report["output"] = int(fields["output"])
    if pending_reads:
        raise ValueError(f"Missing recovery measurements on days {list(pending_reads)}")
    return result


def daily_metrics(log, mode, days, economics):
    for row in summarize(log, mode, days):
        totals = economics[row["day"]]
        output = totals["output_ticks"]
        row.update(constant_price_output=output, common_maintenance_ms=round(totals["common_maintenance_ms"], 3),
                   followup_device_ms=round(totals["followup_device_ms"], 3),
                   input_pipeline_us_per_constant_price_tick=ratio(1000 * row["input_pipeline_ms"], output)
                   if not row["unmeasured_stages"] else None)
        yield row


def record_run(report, destination):
    result, = json.loads(report.read_text())
    fields = ["device", "workgroup", "people", "firms", "scenario_hash", "starting_day",
              "warmup_days", "days", "state_hash_version", "final_state_hash"]
    metadata = {key: result[key] for key in fields}
    metadata["mode"] = result["scenario"].get("commercial_networks", "disabled")
    destination.write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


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
        if words[:1] in (["FROZEN"], ["ALLOCATION"]):
            sample = dict(token.split("=") for token in words[1:])
            key = int(sample["day"]), sample["market"], int(sample["round"])
            timings[key][sample["stage"]][int(sample["trial"])] = int(sample["ns"])
    if not timings:
        raise ValueError("No frozen search rounds. Select the first day after a checkpoint with commercial relationships.")
    stages_seen = set().union(*(stages.keys() for stages in timings.values()))
    searches = [("RequestBroker", "ScanBrokerRelationships")]
    if stages_seen.intersection({"DiscoverBrokers", "ScanRegionalBrokers"}):
        searches.append(("DiscoverBrokers", "ScanRegionalBrokers"))
    with (args.output / "frozen.csv").open("w", newline="") as summary:
        writer = csv.writer(summary)
        writer.writerow(["day", "market", "round", "search", "pairs", "cached_median_us", "uncached_median_us"])
        for key, stages in timings.items():
            for indexed, scanned in searches:
                cached, uncached = stages[indexed], stages[scanned]
                if cached.keys() != uncached.keys() or len(cached) != 4:
                    raise ValueError(f"Incomplete paired timings at {key} for {indexed}")
                writer.writerow([*key, indexed, len(cached),
                                 statistics.median(cached.values()) / 1000,
                                 statistics.median(uncached.values()) / 1000])
    with (args.output / "allocation.csv").open("w", newline="") as summary:
        writer = csv.writer(summary)
        writer.writerow(["day", "market", "round", "pairs", "grouped_median_us", "radix_median_us"])
        if stages_seen.intersection({"Grouped", "Radix"}):
            for key, stages in timings.items():
                grouped, radix = stages["Grouped"], stages["Radix"]
                if grouped.keys() != radix.keys() or len(grouped) != 4:
                    raise ValueError(f"Incomplete allocation timings at {key}")
                writer.writerow([*key, len(grouped), statistics.median(grouped.values()) / 1000,
                                 statistics.median(radix.values()) / 1000])


def main():
    parser = argparse.ArgumentParser(description="Compare GPU input-market profiles at selected simulation days.")
    parser.add_argument("--people", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--days", default="10,100,500,1000")
    parser.add_argument("--latency-days", type=int, default=0, help="Also measure this many unprofiled days after five warm-up days in each mode.")
    parser.add_argument("--execution-profile", action="store_true", help="Replay the scenario with normal GPU graphs and measure whole-day device spans and seller recovery readbacks.")
    parser.add_argument("--binary", type=Path, default=Path("target/release/bad_econ"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--modes", nargs="+", choices=NETWORK_MODES,
                        help="Measure only the selected commercial network modes in a generated scenario.")
    source.add_argument("--frozen-checkpoint", type=Path, help="Replay the active commercial searches and, for paid brokerage, compare initial allocators on the first day after this checkpoint.")
    source.add_argument("--replay-checkpoint", type=Path, help="Measure one day from this checkpoint. With --execution-profile, both timing passes restore the identical economic state.")
    parser.add_argument("--replay-warmup", type=int, default=0, help="Advance this many days from the checkpoint before the reported day, exercising the profiling and graph paths in process.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    days = sorted(set(int(day) for day in args.days.split(",")))
    if not days or min(days) < 1:
        parser.error("profile days must be positive")
    if args.latency_days < 0:
        parser.error("--latency-days must be nonnegative")
    if args.replay_checkpoint and (len(days) != 1 or args.latency_days):
        parser.error("--replay-checkpoint requires one --days value and measures one day")
    if args.replay_warmup < 0 or (args.replay_warmup and (not args.replay_checkpoint or args.replay_warmup >= days[0])):
        parser.error("--replay-warmup requires a checkpoint and a reported day after warm-up")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.frozen_checkpoint is None:
        longitudinal(args, days)
    elif len(days) == 1:
        frozen(args, days[0])
    else:
        parser.error("--frozen-checkpoint requires one --days value, the first day after the checkpoint")


def scenarios(args, directory):
    if args.replay_checkpoint:
        yield "checkpoint", ["--restore", args.replay_checkpoint]
    else:
        config = directory / "scenario.json"
        scenario = json.loads(subprocess.check_output([
            args.binary, "scenario", "--people", str(args.people), "--seed", str(args.seed)
        ]))
        for mode in dict.fromkeys(args.modes or NETWORK_MODES):
            scenario["commercial_networks"] = mode
            config.write_text(json.dumps(scenario))
            yield mode, ["--scenario", config]


def longitudinal(args, days):
    base_env = {k: v for k, v in os.environ.items() if not k.startswith("BAD_ECON_PROFILE_")}
    profile_days = range(days[0] - args.replay_warmup, days[0] + 1) if args.replay_warmup else days
    env = dict(base_env, BAD_ECON_PROFILE_DAY=",".join(map(str, profile_days)), BAD_ECON_PROFILE_COMMERCIAL="1")
    latencies = []
    quantities = []
    execution = []
    with tempfile.TemporaryDirectory() as temp, (args.output / "comparison.csv").open("w", newline="") as summary:
        writer = None
        for name, source in scenarios(args, Path(temp)):
            count = 1 if args.replay_checkpoint else max(days)
            command = [args.binary, "benchmark", *source, "--warmup", str(args.replay_warmup), "--days", str(count)]
            log = args.output / f"{name}.log"
            detail_report = Path(temp) / "benchmark.json"
            with log.open("w") as stderr:
                subprocess.run([*command, "--output", detail_report], env=env, stderr=stderr, check=True)
            detail = record_run(detail_report, args.output / f"{name}-run.json")
            if args.replay_checkpoint and detail["starting_day"] + 1 != days[0]:
                raise ValueError(f"Replay reached day {detail['starting_day'] + 1}, requested {days[0]}")
            mode = detail["mode"]
            good_rows, economic = economic_metrics(log, mode)
            quantities.extend(r for r in good_rows if r["day"] in days)
            if args.execution_profile:
                path = args.output / f"execution-{name}.log"
                profile = dict(base_env, BAD_ECON_PROFILE_DAY=env["BAD_ECON_PROFILE_DAY"], BAD_ECON_PROFILE_RECOVERY="1",
                               BAD_ECON_PROFILE_DAY_SPAN="1")
                report = Path(temp) / "execution.json"
                with path.open("w") as stderr:
                    subprocess.run([*command, "--output", report], env=profile, stderr=stderr, check=True)
                observed = record_run(report, args.output / f"execution-{name}.json")
                if observed["final_state_hash"] != detail["final_state_hash"]:
                    raise ValueError(f"Graph and stage-profiled runs diverged for {mode}")
                performance = execution_metrics(path)
                for day in days:
                    c = performance[day]
                    if not c["span_ns"] or c["output"] != economic[day]["output_ticks"]:
                        raise ValueError(f"Day span or economic output mismatch for {mode} on day {day}")
                    execution.append(dict(mode=mode, day=day, whole_day_device_ms=c["span_ns"] / 1e6,
                        device_ns_per_constant_price_tick=ratio(c["span_ns"], c["output"]),
                        retry_readbacks=c["readbacks"], retry_readback_ms=c["read_ns"] / 1e6,
                        empty_readbacks=c["empty_reads"], empty_readback_ms=c["empty_read_ns"] / 1e6,
                        followup_markets=c["followups"], followup_host_ms=c["follow_host_ns"] / 1e6,
                        primary_graph_records=c["primary_records"], primary_graph_replays=c["primary_replays"],
                        followup_graph_records=c["graph_records"], followup_graph_replays=c["graph_replays"]))
            for record in daily_metrics(log, mode, days, economic):
                if writer is None:
                    writer = csv.DictWriter(summary, fieldnames=record.keys())
                    writer.writeheader()
                writer.writerow(record)
            summary.flush()
            if args.latency_days:
                report = args.output / f"latency-{mode}.json"
                with (args.output / f"latency-{mode}.log").open("w") as stderr:
                    subprocess.run([args.binary, "benchmark", *source, "--warmup", "5",
                                    "--days", str(args.latency_days), "--output", report],
                                   env=base_env,
                                   stderr=stderr, check=True)
                run, = json.loads(report.read_text())
                samples = sorted(day["seconds"] * 1000 for day in run["daily"])
                latencies.append([mode, len(samples), statistics.median(samples),
                                  samples[math.ceil(0.95 * len(samples)) - 1]])
    for filename, rows in [("quantities.csv", quantities), ("execution.csv", execution)]:
        if rows:
            with (args.output / filename).open("w", newline="") as report:
                writer = csv.DictWriter(report, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
    if latencies:
        with (args.output / "latency.csv").open("w", newline="") as report:
            writer = csv.writer(report)
            writer.writerow(["mode", "days", "median_ms", "p95_ms"])
            writer.writerows(latencies)


if __name__ == "__main__":
    main()
