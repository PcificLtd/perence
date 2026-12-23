import csv
import datetime
import json
import os
import pathlib
import subprocess
import sys
import threading
import time


QUERY = "index,driver_version,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,memory.used,utilization.gpu"


def available_cpus():
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count()


def group_snapshot(root=pathlib.Path("/sys/fs/cgroup")):
    def read(name):
        try:
            return (root/name).read_text("ascii").strip()
        except (OSError, UnicodeError):
            return ""

    stat = read("cpu/cpu.stat")
    if stat:
        version = 1
        quota, period = read("cpu/cpu.cfs_quota_us"), read("cpu/cpu.cfs_period_us")
        memory = read("memory/memory.usage_in_bytes")
    else:
        stat = read("cpu.stat")
        if not stat:
            return {}
        version = 2
        quota, _, period = read("cpu.max").partition(" ")
        memory = read("memory.current")
    result = dict(version=version)
    if period.isdecimal() and int(period):
        if quota in {"-1", "max"}:
            result["quota_cpus"] = None
        elif quota.isdecimal():
            result["quota_cpus"] = int(quota)/int(period)
    if memory.isdecimal():
        result["memory_bytes"] = int(memory)
    counters = {"nr_periods": "periods", "nr_throttled": "throttled_periods",
                "throttled_time" if version == 1 else "throttled_usec": "throttled_ns"}
    for line in stat.splitlines():
        key, _, value = line.partition(" ")
        if key in counters and value.isdecimal():
            result[counters[key]] = int(value) * (1000 if key == "throttled_usec" else 1)
    return result


def group_usage(before, after):
    if not before or before["version"] != after.get("version"):
        return {}
    out = {k: before[k] for k in ("version", "quota_cpus") if k in before}
    for key in ("periods", "throttled_periods", "throttled_ns"):
        if key in before and after.get(key, -1) >= before[key]:
            out[key+"_delta"] = after[key]-before[key]
    for point, data in (("start", before), ("end", after)):
        if "memory_bytes" in data:
            out[f"memory_{point}_bytes"] = data["memory_bytes"]
    return out


def measure(folder, command):
    folder.mkdir(parents=True, exist_ok=False)
    start = threading.Event()
    finish = threading.Event()
    power = []
    errors = []

    def sample():
        try:
            with (folder / "gpu.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["unix_ns"] + QUERY.split(","))
                while True:
                    raw = subprocess.check_output(["nvidia-smi", "--query-gpu="+QUERY,
                                                   "--format=csv,noheader,nounits"], text=True, timeout=10)
                    stamp = time.time_ns()
                    row = [s.strip() for s in raw.strip().split(",")]
                    if len(row) != 9 or row[0] != "0":
                        raise RuntimeError("expected one GPU")
                    power.append((stamp, float(row[4])))
                    writer.writerow([stamp]+row)
                    handle.flush()
                    start.set()
                    if finish.is_set():
                        break
                    finish.wait(0.1)
        except Exception as error:
            errors.append(str(error))
            start.set()

    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    start.wait()
    if errors:
        raise RuntimeError(errors)
    cpus = available_cpus()
    before = group_snapshot()
    t0 = time.time_ns()
    try:
        with (folder/"output.log").open("wb") as handle:
            with subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT) as result:
                _, status, usage = os.wait4(result.pid, 0)
                result.returncode = os.waitstatus_to_exitcode(status)
    finally:
        t1 = time.time_ns()
        finish.set()
        after = group_snapshot()
        worker.join()
    joules = 0
    for (a, x), (b, y) in zip(power, power[1:]):
        u, v = max(t0, a), min(t1, b)
        if v > u:
            joules += (v-u) * (x + (y-x)*((u-a)+(v-a))/(2*(b-a))) / 1e9
    elapsed = (t1-t0)/1e9
    child = dict(user_s=usage.ru_utime, system_s=usage.ru_stime, minor_faults=usage.ru_minflt,
                 major_faults=usage.ru_majflt, inblock=usage.ru_inblock, oublock=usage.ru_oublock,
                 largest_rss_bytes=usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024))
    host = dict(available_cpus=cpus, cgroup=group_usage(before, after), command_and_waited_children=child)
    summary = dict(command=command, status=result.returncode, start_utc=datetime.datetime.fromtimestamp(
        t0/1e9, datetime.timezone.utc).isoformat(), start_ns=t0, end_ns=t1, elapsed_s=elapsed,
        samples=len(power), joules=joules, mean_w=joules/elapsed, errors=errors, host=host)
    print(json.dumps(summary))
    (folder/"run.json").write_text(json.dumps(summary, indent=2)+"\n")
    if errors:
        raise RuntimeError(errors)
    return result.returncode


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[2] != "--":
        raise SystemExit("usage: record.py DIRECTORY -- COMMAND ...")
    sys.exit(measure(pathlib.Path(sys.argv[1]), sys.argv[3:]))
