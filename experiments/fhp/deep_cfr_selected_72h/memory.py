"""Periodically persist Linux memory observations, including during checkpointing."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import threading

LOGGER = logging.getLogger(__name__)


def _proc_kib(path):
    values = {}
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[2] == "kB":
            values[fields[0].rstrip(":")] = int(fields[1])
    return values


def memory_sample(proc_root=Path("/proc")):
    status = _proc_kib(proc_root / "self/status")
    system = _proc_kib(proc_root / "meminfo")
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "rss_kib": status["VmRSS"], "peak_rss_kib": status["VmHWM"],
        "vm_available_kib": system["MemAvailable"],
        "vm_total_kib": system["MemTotal"],
    }


@contextmanager
def memory_monitor(output_dir, *, interval=30.0, sample=memory_sample):
    """Flush to disk and Cloud Logging every 30 seconds, not just at clean exit."""
    output = Path(output_dir) / "memory_usage.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()

    def record():
        try:
            row = sample()
            text = json.dumps(row, sort_keys=True)
            with output.open("a") as stream:
                stream.write(text + "\n")
                stream.flush()
            LOGGER.info("memory_usage %s", text)
        except (OSError, KeyError, ValueError) as exc:
            LOGGER.warning("Memory sampling unavailable: %s", exc)

    def poll():
        while not stop.wait(interval):
            record()

    record()
    thread = threading.Thread(target=poll, name="memory-monitor", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=2)
        record()
