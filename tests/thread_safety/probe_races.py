"""Probes for specific thread-safety hazards in botocore.

Run:  python probe_races.py
Run under free-threaded build:  python3.14t probe_races.py

Each probe returns a verdict dict. We use two independent strategies per
hazard where possible:

  A) identity-invariant: N threads build the same lazy singleton; if >1
     distinct object is produced, the lazy-init raced.
  B) delay-injection: a sleep is patched into the check->set window to force
     the race deterministically, so a single run is conclusive.

The probes drive the public API (botocore.session.Session) with no network
calls -- credential/config lookups resolve against the local (typically empty)
environment, which is the lazy-init path we care about.
"""

import threading
import time

import botocore.session
import botocore.hooks
import botocore.loaders
import botocore.configloader

from harness import (
    aggressive_switching,
    run_threads,
    distinct_identities,
    gil_status,
)

N = 32  # worker threads per probe


def probe_component_locator_identity():
    """ComponentLocator.get_component lazy-builds a deferred component without
    a lock. N threads racing should observe the same object; >1 distinct id
    indicates double-instantiation."""
    sess = botocore.session.Session()

    def grab(idx):
        # endpoint_resolver is a lazily-registered (deferred) component.
        return sess.get_component('endpoint_resolver')

    with aggressive_switching():
        results, errors = run_threads(grab, N)

    distinct = distinct_identities(results)
    return {
        'hazard': 'ComponentLocator.get_component double-build',
        'strategy': 'identity-invariant',
        'distinct_objects': distinct,
        'expected_safe': 1,
        'raced': distinct > 1,
        'errors': [repr(e) for e in errors if e],
    }


def probe_component_locator_delay_injection():
    """Same hazard, but force the window open by injecting a delay between the
    'name in self._deferred' check and the factory call. Deterministic."""
    sess = botocore.session.Session()

    build_count = {'n': 0}
    count_lock = threading.Lock()

    # Wrap the deferred factory so we can count how many times it actually runs
    # and slow it down to coincide threads. endpoint_resolver is lazily
    # registered on the session's _internal_components locator.
    locator = sess._internal_components
    orig_factory = locator._deferred['endpoint_resolver']

    def slow_factory():
        with count_lock:
            build_count['n'] += 1
        time.sleep(0.02)  # hold the window open
        return orig_factory()

    locator._deferred['endpoint_resolver'] = slow_factory

    def grab(idx):
        return sess.get_component('endpoint_resolver')

    results, errors = run_threads(grab, N)
    distinct = distinct_identities(results)
    return {
        'hazard': 'ComponentLocator.get_component double-build',
        'strategy': 'delay-injection (counts real factory invocations)',
        'factory_invocations': build_count['n'],
        'distinct_objects': distinct,
        'expected_safe': 1,
        'raced': build_count['n'] > 1 or distinct > 1,
        'errors': [repr(e) for e in errors if e],
    }


def probe_get_credentials_double_load():
    """Session.get_credentials lazy-loads self._credentials with a
    check-then-act. Inject a delay into the resolver so threads race, and count
    how many times credentials are actually loaded."""
    sess = botocore.session.Session()

    load_count = {'n': 0}
    lock = threading.Lock()

    class CountingProvider:
        def load_credentials(self):
            with lock:
                load_count['n'] += 1
            time.sleep(0.02)
            # Return a sentinel object (identity matters, not validity).
            return object()

    sess._components.register_component('credential_provider', CountingProvider())

    def grab(idx):
        return sess.get_credentials()

    results, errors = run_threads(grab, N)
    distinct = distinct_identities(results)
    return {
        'hazard': 'Session.get_credentials double-load',
        'strategy': 'delay-injection + load counting',
        'load_invocations': load_count['n'],
        'distinct_credential_objects': distinct,
        'expected_safe': 1,
        'raced': load_count['n'] > 1 or distinct > 1,
        'errors': [repr(e) for e in errors if e],
    }


def probe_full_config_double_parse():
    """Session.full_config lazy-parses config files into self._config with
    check-then-act, then mutates the dict in a merge loop. Count parses and
    check for a consistent single cached dict."""
    sess = botocore.session.Session()

    parse_count = {'n': 0}
    lock = threading.Lock()

    orig_load = botocore.configloader.load_config

    def counting_load(path):
        with lock:
            parse_count['n'] += 1
        time.sleep(0.02)
        return {'profiles': {}}

    botocore.configloader.load_config = counting_load
    try:
        def grab(idx):
            return sess.full_config

        results, errors = run_threads(grab, N)
        distinct = distinct_identities(results)
    finally:
        botocore.configloader.load_config = orig_load

    return {
        'hazard': 'Session.full_config double-parse',
        'strategy': 'delay-injection + parse counting',
        'parse_invocations': parse_count['n'],
        'distinct_config_dicts': distinct,
        'expected_safe': 1,
        'raced': parse_count['n'] > 1 or distinct > 1,
        'errors': [repr(e) for e in errors if e],
    }


def probe_emitter_trie_corruption():
    """HierarchicalEmitter handler register/unregister mutate a shared
    _PrefixTrie and _lookup_cache with no lock. Register and emit concurrently
    and check the trie stays internally consistent and all registered handlers
    remain findable."""
    emitter = botocore.hooks.HierarchicalEmitter()

    n_handlers = 200
    def handler_factory(i):
        def _h(**kwargs):
            return i
        return _h

    n_threads = 12
    n_rounds = 60
    handlers = [
        [handler_factory(t * 1000 + r) for r in range(n_rounds)]
        for t in range(n_threads)
    ]
    errors = []
    err_lock = threading.Lock()

    # The Python-level race that survives even free-threaded CPython's
    # per-object dict/list locking is the check-then-act node creation in
    # _PrefixTrie.append_item:
    #     if part not in current['children']:
    #         current['children'][part] = new_child   # two threads -> one wins
    # If two threads register handlers under the same not-yet-existing path at
    # the same instant, both build a fresh child node and one overwrites the
    # other, dropping the loser's handler (and any subtree under it).
    #
    # To exercise that window, each round all threads register their own
    # handler under the same fresh event name, released together by a per-round
    # barrier so the node-creation race happens simultaneously, repeatedly.
    round_barrier = threading.Barrier(n_threads)

    def worker(idx):
        try:
            for r in range(n_rounds):
                round_barrier.wait()
                emitter.register(f'round{r}.evt', handlers[idx][r])
        except threading.BrokenBarrierError:
            pass
        except Exception as e:
            with err_lock:
                errors.append(repr(e))

    with aggressive_switching():
        threads = [
            threading.Thread(target=worker, args=(i,))
            for i in range(n_threads)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    # Invariant: in every round, all n_threads handlers must be findable under
    # that round's event name. A lost node-creation drops the loser's handler.
    missing = 0
    for r in range(n_rounds):
        found = set(map(id, emitter._handlers.prefix_search(f'round{r}.evt')))
        for t in range(n_threads):
            if id(handlers[t][r]) not in found:
                missing += 1

    return {
        'hazard': 'HierarchicalEmitter trie/cache corruption',
        'strategy': 'round-synchronized same-path node-creation race',
        'handlers_expected': n_threads * n_rounds,
        'handlers_missing_after': missing,
        'expected_safe': 0,
        'raced': missing > 0 or len(errors) > 0,
        'errors': errors[:10],
    }


# GATING probes target hazards that have been fixed. If any of these races,
# it is a regression and the process exits non-zero to fail CI.
GATING_PROBES = [
    probe_component_locator_identity,
    probe_component_locator_delay_injection,
    probe_get_credentials_double_load,
    probe_full_config_double_parse,
    probe_emitter_trie_corruption,
]

# KNOWN-UNFIXED probes document races that are real but not yet fixed. They are
# reported, but do not fail CI -- otherwise the gate would stay red for a
# separate, out-of-scope issue. Promote a probe to GATING_PROBES once its
# hazard is fixed. (Currently empty: the HierarchicalEmitter trie race has been
# fixed and promoted to gating.)
KNOWN_UNFIXED_PROBES = []


def _run_group(probes):
    any_raced = False
    for probe in probes:
        # Re-run each probe a few times; races are probabilistic on the GIL
        # build, so one run is not enough to call it clean.
        verdicts = [probe() for _ in range(5)]
        raced = any(v['raced'] for v in verdicts)
        any_raced = any_raced or raced
        # Report the most-damning run.
        worst = max(
            verdicts, key=lambda v: (v['raced'], len(v.get('errors', [])))
        )
        flag = 'RACED' if raced else 'clean'
        print(f"[{flag}] {worst['hazard']}  ({worst['strategy']})")
        for k, v in worst.items():
            if k in ('hazard', 'strategy', 'raced'):
                continue
            print(f"        {k}: {v}")
        print()
    return any_raced


def main():
    print(f"=== botocore Session race probes [{gil_status()} build] ===\n")
    print("--- Gating hazards (fixed; a race here fails CI) ---\n")
    gating_raced = _run_group(GATING_PROBES)
    print("--- Known-unfixed hazards (reported, non-gating) ---\n")
    unfixed_raced = _run_group(KNOWN_UNFIXED_PROBES)

    print("=" * 60)
    if unfixed_raced:
        print(
            "NOTE: a known-unfixed hazard raced (expected; non-gating). "
            "See hooks.py emitter trie."
        )
    print(
        "RESULT:",
        "REGRESSION - gating race detected"
        if gating_raced
        else "no gating races detected",
    )
    # Only gating races fail the build.
    return gating_raced


if __name__ == '__main__':
    raced = main()
    raise SystemExit(1 if raced else 0)
