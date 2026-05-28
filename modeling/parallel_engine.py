"""Parallel processing engine for patient-level parallelism.

Provides a reusable wrapper around ThreadPoolExecutor with:
- Real-time tqdm progress bar
- Per-item exception isolation (one failure does not stop others)
- Ordered results collection
- Configurable max_workers
"""

import logging
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from tqdm import tqdm

logger = logging.getLogger(__name__)


def parallel_process(
    items: List[Tuple[str, Any]],
    process_fn: Callable[[str, Any], Any],
    max_workers: int = 10,
    desc: str = "Processing",
    unit: str = "items",
) -> Dict[str, Any]:
    """Process items in parallel with progress reporting and error isolation.

    Args:
        items: List of (item_id, item_data) tuples.
               item_id is a string key for tracking (e.g., patient ID).
               item_data is passed as the second argument to process_fn.
        process_fn: Callable(item_id, item_data) -> result.
                    Must be thread-safe.
        max_workers: Maximum concurrent worker threads (default 10).
        desc: tqdm progress bar description.
        unit: tqdm unit label.

    Returns:
        Dict mapping item_id -> result. Items that raised exceptions
        have None as their result value.
    """
    if not items:
        return {}

    results: Dict[str, Any] = {}
    results_lock = threading.Lock()

    with tqdm(total=len(items), desc=desc, unit=unit) as pbar:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_map = {}
            for item_id, item_data in items:
                future = executor.submit(process_fn, item_id, item_data)
                future_map[future] = item_id

            for future in as_completed(future_map):
                item_id = future_map[future]
                try:
                    result = future.result()
                    with results_lock:
                        results[item_id] = result
                except Exception:
                    logger.error(
                        "Error processing %s: %s",
                        item_id,
                        traceback.format_exc(),
                    )
                    with results_lock:
                        results[item_id] = None
                pbar.update(1)
                pbar.set_postfix(item=str(item_id)[:40])

    return results


def run_day_tasks(
    items: List[Tuple[str, Any]],
    process_fn: Callable[[str, Any], Any],
    max_workers: int = 1,
) -> Dict[str, Any]:
    """Process items with optional parallelism (no progress bar).

    Lightweight wrapper for nested use inside process_one_patient.
    When max_workers <= 1, processes sequentially to avoid thread overhead.
    When max_workers > 1, uses ThreadPoolExecutor for parallel execution.

    Args:
        items: List of (item_id, item_data) tuples.
        process_fn: Callable(item_id, item_data) -> result. Must be thread-safe.
        max_workers: Max concurrent workers. Default 1 (sequential).

    Returns:
        Dict mapping item_id -> result. Failed items map to None.
    """
    if not items:
        return {}

    if max_workers <= 1:
        results: Dict[str, Any] = {}
        for item_id, item_data in items:
            try:
                results[item_id] = process_fn(item_id, item_data)
            except Exception:
                logger.error(
                    "Error in day task %s: %s",
                    item_id,
                    traceback.format_exc(),
                )
                results[item_id] = None
        return results

    results = {}
    results_lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {}
        for item_id, item_data in items:
            future = executor.submit(process_fn, item_id, item_data)
            future_map[future] = item_id

        for future in as_completed(future_map):
            item_id = future_map[future]
            try:
                result = future.result()
                with results_lock:
                    results[item_id] = result
            except Exception:
                logger.error(
                    "Error in day task %s: %s",
                    item_id,
                    traceback.format_exc(),
                )
                with results_lock:
                    results[item_id] = None

    return results
