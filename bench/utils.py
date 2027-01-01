import importlib
import json
import os
import platform
import statistics
import time
from collections.abc import Callable, Iterable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

RESULTS = Path(__file__).parent / "results"


def package_version(name: str) -> str | None:
    """Return an installed package version, or None if unavailable."""
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def env_info() -> dict[str, Any]:
    """Collect environment information without requiring PyTorch."""

    torch_version = package_version("torch")
    transformers_version = package_version("transformers")
    psutil_version = package_version("psutil")

    threads = None
    if torch_version is not None:
        torch = importlib.import_module("torch")
        threads = torch.get_num_threads()

    ram_gb = None
    if psutil_version is not None:
        psutil = importlib.import_module("psutil")
        ram_gb = round(psutil.virtual_memory().total / 2**30, 1)

    return {
        "python": platform.python_version(),
        "torch": torch_version,
        "transformers": transformers_version,
        "psutil": psutil_version,
        "threads": threads,
        "cpu": platform.processor(),
        "logical_cores": os.cpu_count(),
        "ram_gb": ram_gb,
    }


def rss_mb() -> float:
    """Return current process resident memory in MiB."""

    try:
        psutil = importlib.import_module("psutil")
    except ImportError as exc:
        raise RuntimeError(
            "RSS measurement requires psutil. Install it with: uv add psutil"
        ) from exc

    return psutil.Process().memory_info().rss / 2**20


def timed(
    fn: Callable,
    *args: Any,
    warmup: int = 1,
    repeats: int = 5,
    **kwargs: Any,
) -> list[float]:
    """Run a function repeatedly and return measured durations in seconds."""

    if warmup < 0:
        raise ValueError("warmup cannot be negative.")

    if repeats < 1:
        raise ValueError("repeats must be at least 1.")

    for _ in range(warmup):
        fn(*args, **kwargs)

    times = []

    for _ in range(repeats):
        start = time.perf_counter()
        fn(*args, **kwargs)
        times.append(time.perf_counter() - start)

    return times


def summarize(times: Iterable[float]) -> dict[str, float | int]:
    """Summarize measured durations in seconds."""

    sorted_times = sorted(times)

    if not sorted_times:
        raise ValueError("Cannot summarize an empty collection of timings.")

    return {
        "n": len(sorted_times),
        "min": sorted_times[0],
        "median": statistics.median(sorted_times),
        "max": sorted_times[-1],
    }


def save(
    name: str,
    rows: Any,
    meta: dict | None = None,
) -> Path:
    """Save experiment results as JSON."""

    if not name or Path(name).name != name:
        raise ValueError("name must be a non-empty filename without a path.")

    RESULTS.mkdir(parents=True, exist_ok=True)

    output = {
        "env": env_info(),
        "meta": meta or {},
        "rows": rows,
    }

    output_path = RESULTS / f"{name}.json"

    output_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return output_path