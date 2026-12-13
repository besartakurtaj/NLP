"""Compare runtime and Python-traced memory on held-out NLP datasets."""
import gc
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter, process_time
import tracemalloc

import numpy as np
from normalizer import Normalizer


def measure(operation, repeats):
    """Measure time separately from memory tracing to avoid tracing overhead."""
    wall, cpu = [], []
    for _ in range(repeats):
        gc.collect()
        start, cpu_start = perf_counter(), process_time()
        result = operation()
        cpu.append(process_time() - cpu_start)
        wall.append(perf_counter() - start)
        del result
    gc.collect()
    tracemalloc.start()
    try:
        result = operation()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    del result
    return {"wall_seconds_median": median(wall), "cpu_seconds_median": median(cpu),
            "peak_traced_bytes": peak, "wall_seconds_samples": wall, "cpu_seconds_samples": cpu}


def run_benchmark(records, fit_system, output, repeats):
    """Compare the same posts and fixed classifier for each domain."""
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    report = {
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "platform": platform.platform(), "processor": platform.processor()},
        "repeats": repeats,
        "protocol": {
            "setup": "Normalizer construction, development tuning and classifier fitting; excludes corpus construction and file I/O.",
            "inference": "Normalization alone and normalization plus sentiment prediction on identical held-out posts; one warm-up pass and median of repeated timings.",
            "memory": "Peak allocations traced by tracemalloc in a separate run; excludes pre-existing models and may omit native allocations. Not total process RAM.",
            "cpu": "Process CPU time in seconds, not CPU utilization percentage."
        }, "domains": {}}
    for domain, split in (("reviews", "test"), ("forum", "reddit")):
        def setup():
            Normalizer.best_candidate.cache_clear()
            return fit_system(records, domain)

        setup_metrics = measure(setup, repeats)
        normalizer, classifier, margins = setup()
        posts = [row.raw for row in records[split]]
        scores = {}
        for mode in ("raw", "rules", "frequency", "neural"):
            def normalize_batch():
                return [normalizer.normalize(post, mode, margins.get(mode, 0.0)) for post in posts]

            def full_batch():
                return classifier.predict(normalize_batch())

            normalizer.best_candidate.cache_clear()
            full_batch()  # Warm-up, excluded from timing.
            normalization = measure(normalize_batch, repeats)
            pipeline = measure(full_batch, repeats)
            for metrics in (normalization, pipeline):
                seconds = metrics["wall_seconds_median"]
                metrics["milliseconds_per_post"] = 1000 * seconds / len(posts)
                metrics["posts_per_second"] = len(posts) / seconds if seconds else None
            scores[mode] = {"normalization": normalization, "pipeline": pipeline}
        report["domains"][domain] = {"test_split": split, "posts": len(posts),
                                      "setup": setup_metrics, "methods": scores}
        print(f"\n{domain.upper()} ({len(posts)} held-out posts)")
        print(f"Setup: {setup_metrics['wall_seconds_median']:.4f} s (median)")
        print(f"{'Method':12} {'Norm ms/post':>14} {'Pipeline ms/post':>17} {'Pipeline peak KiB':>19}")
        for mode, score in scores.items():
            print(f"{mode:12} {score['normalization']['milliseconds_per_post']:14.4f} "
                  f"{score['pipeline']['milliseconds_per_post']:17.4f} "
                  f"{score['pipeline']['peak_traced_bytes']/1024:19.2f}")
    path = Path(output) / "results" / "performance.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nPerformance measurements written to {path.resolve()}")
    return report
