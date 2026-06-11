# Thread-safety probes

Deterministic race-detection probes for `botocore.session.Session` and the
component machinery it shares across threads. These complement the pytest
regression tests in `tests/unit/test_session_threadsafety.py`.

## Why these exist (and why stress testing isn't enough)

Data races are timing-dependent and non-deterministic. A stress test can pass
thousands of times and fail on the next run, because:

- The GIL hides races. On a default CPython build the interpreter often
  doesn't switch threads at the vulnerable instruction, so racy code works
  almost always. The free-threaded (no-GIL) build removes that accidental
  protection, which is why CI runs these on `3.14t`.
- Lazy-init races are one-shot. Many session races only occur on the first
  access to a component; a long stress loop mostly exercises already-
  initialized state and doesn't hit the window.

So instead of trying to catch a race, these probes force the window open and
assert an invariant:

- delay-injection: a `sleep()` is monkeypatched into the lazy-init window
  (between the "is it built yet?" check and the assignment), so concurrent
  first-access overlaps if the code isn't locked. We then count how many times
  the factory ran (should be 1).
- identity-invariant: N threads fetch the same lazy singleton and we assert
  every thread observed the same object id. >1 distinct object indicates a
  double-build, even when nothing crashed.
- single-entry tripwire (`harness.SingleEntryTripwire`): a non-reentrant guard
  that records if two threads are inside a critical section at once.
- `sys.setswitchinterval(1e-9)` widens race windows on the GIL build.

Each probe process exits non-zero if a gating race is detected, so it doubles
as a CI gate (see `.github/workflows/thread-safety.yml`).

## Running

```bash
# Normal (GIL) build
python probe_races.py
python probe_integration.py

# Free-threaded (no-GIL) build
python3.14t probe_races.py
python3.14t probe_integration.py
```

| File | What it covers |
|------|----------------|
| `harness.py` | reusable primitives: aggressive switching, barrier-synced thread runner, identity counter, single-entry tripwire |
| `probe_races.py` | per-hazard probes: ComponentLocator double-build, get_credentials double-load, full_config double-parse, emitter trie |
| `probe_integration.py` | end-to-end: many threads creating clients on one shared Session; catches deadlock and cross-thread contamination |

## A probe only has value if it fails on broken code

Before trusting a green run, confirm the probe goes red on unfixed code
(revert the lock, rerun, see it fail). A probe that can't fail proves nothing.
