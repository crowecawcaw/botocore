"""Race-detection harness for botocore Session thread-safety.

Stress testing alone is a poor discovery tool because the GIL hides races and
lazy-init races are one-shot. Instead we use three deterministic techniques:

  1. delay-injection  - monkeypatch a yield/sleep into the lazy-init window
                        (between the check and the set) to force the race open.
  2. identity-invariant - have N threads grab a lazily-built singleton and
                          assert they all observe the same object id(). A race
                          produces >1 distinct object -> clean, deterministic
                          signal even when nothing crashes.
  3. single-entry tripwire - a non-reentrant guard dropped into a critical
                            section that raises if two threads are inside.

We also expose a schedule-fuzzing context manager (setswitchinterval) and the
harness is meant to be run under both the normal (GIL) build and the
free-threaded (no-GIL) build.

Nothing here imports test-only helpers; it drives the public API so the
results reflect what a user sharing a Session across threads would hit.
"""

import sys
import threading
import time
from contextlib import contextmanager


@contextmanager
def aggressive_switching(interval=1e-9):
    """Force the interpreter to switch threads as often as possible.

    Widens race windows on the GIL build. No-op effect on free-threaded
    builds (real parallelism already), but harmless.
    """
    old = sys.getswitchinterval()
    sys.setswitchinterval(interval)
    try:
        yield
    finally:
        sys.setswitchinterval(old)


class Barrier:
    """Thin wrapper so all worker threads start the contended op together,
    maximizing the chance of overlap at the exact window we care about."""

    def __init__(self, n):
        self._b = threading.Barrier(n)

    def wait(self):
        self._b.wait()


def run_threads(target, n_threads, *args, **kwargs):
    """Run `target(barrier, results, idx, *args)` on n threads, return results list.

    Each worker waits on a shared barrier before doing the contended operation,
    so all threads hit the window at once.
    """
    barrier = Barrier(n_threads)
    results = [None] * n_threads
    errors = [None] * n_threads

    def worker(idx):
        try:
            barrier.wait()
            results[idx] = target(idx, *args, **kwargs)
        except Exception as e:  # noqa: BLE001 - we want to surface any race-induced crash
            errors[idx] = e

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results, errors


class SingleEntryTripwire:
    """Raises if two threads are inside the guarded region simultaneously.

    Usage: wrap a factory/critical-section so concurrent entry is detected
    even when it doesn't corrupt anything on this particular run.
    """

    def __init__(self, name="critical-section"):
        self.name = name
        self._lock = threading.Lock()
        self.violations = 0
        self.max_concurrency = 0
        self._current = 0
        self._meta = threading.Lock()

    @contextmanager
    def guard(self):
        entered_non_reentrant = self._lock.acquire(blocking=False)
        with self._meta:
            self._current += 1
            if self._current > self.max_concurrency:
                self.max_concurrency = self._current
            if not entered_non_reentrant:
                self.violations += 1
        try:
            # Hold a beat so overlapping threads actually coincide in time.
            time.sleep(0.005)
            yield entered_non_reentrant
        finally:
            with self._meta:
                self._current -= 1
            if entered_non_reentrant:
                self._lock.release()


def distinct_identities(results):
    """Given a list of objects returned by N threads, return the count of
    distinct object identities. >1 means a lazy singleton was built more
    than once == a proven race."""
    return len({id(r) for r in results if r is not None})


def gil_status():
    if hasattr(sys, "_is_gil_enabled"):
        return "no-GIL" if not sys._is_gil_enabled() else "GIL"
    return "GIL(legacy)"
