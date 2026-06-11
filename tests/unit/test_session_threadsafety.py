# Copyright 2024 Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"). You
# may not use this file except in compliance with the License. A copy of
# the License is located at
#
# http://aws.amazon.com/apache2.0/
#
# or in the "license" file accompanying this file. This file is
# distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
# ANY KIND, either express or implied. See the License for the specific
# language governing permissions and limitations under the License.
"""Thread-safety regression tests for botocore Session.

These tests use *deterministic* race-detection techniques rather than relying
on a stress test happening to hit a narrow race window:

* delay-injection: a sleep is injected into the lazy-init window (between the
  "is it built yet?" check and the assignment) so that, if the code were not
  properly locked, multiple threads are guaranteed to build the component
  concurrently. We then count how many times the factory actually ran.
* identity-invariant: N threads fetch the same lazily-built singleton; a
  thread-safe implementation must hand every thread the *same* object.

Each test forces an aggressive thread switch interval to widen race windows on
the GIL build, and the same assertions hold on a free-threaded (no-GIL) build.
"""

import sys
import threading
import time
from contextlib import contextmanager

import botocore.configloader
import botocore.session
from botocore.hooks import HierarchicalEmitter


@contextmanager
def aggressive_switching(interval=1e-9):
    old = sys.getswitchinterval()
    sys.setswitchinterval(interval)
    try:
        yield
    finally:
        sys.setswitchinterval(old)


def _run_concurrently(target, n_threads):
    """Run target(idx) on n_threads, all released from a barrier together."""
    barrier = threading.Barrier(n_threads)
    results = [None] * n_threads
    errors = [None] * n_threads

    def worker(idx):
        try:
            barrier.wait()
            results[idx] = target(idx)
        except Exception as e:  # noqa: BLE001
            errors[idx] = e

    threads = [
        threading.Thread(target=worker, args=(i,)) for i in range(n_threads)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
        assert not t.is_alive(), "thread did not finish; possible deadlock"

    assert not any(errors), f"worker errors: {[repr(e) for e in errors if e]}"
    return results


N_THREADS = 32


def test_get_component_builds_lazy_component_once():
    # endpoint_resolver is a lazily-registered internal component whose factory
    # we slow down to force concurrent first-access to overlap.
    session = botocore.session.Session()
    locator = session._internal_components
    build_count = [0]
    count_lock = threading.Lock()
    orig_factory = locator._deferred['endpoint_resolver']

    def slow_factory():
        with count_lock:
            build_count[0] += 1
        time.sleep(0.02)
        return orig_factory()

    locator._deferred['endpoint_resolver'] = slow_factory

    with aggressive_switching():
        results = _run_concurrently(
            lambda idx: session.get_component('endpoint_resolver'), N_THREADS
        )

    assert build_count[0] == 1, "lazy factory ran more than once"
    assert len({id(r) for r in results}) == 1, "threads saw different objects"


def test_get_credentials_loads_once():
    session = botocore.session.Session()
    load_count = [0]
    lock = threading.Lock()

    class CountingProvider:
        def load_credentials(self):
            with lock:
                load_count[0] += 1
            time.sleep(0.02)
            return object()

    session._components.register_component(
        'credential_provider', CountingProvider()
    )

    with aggressive_switching():
        results = _run_concurrently(
            lambda idx: session.get_credentials(), N_THREADS
        )

    assert load_count[0] == 1, "credentials loaded more than once"
    assert len({id(r) for r in results}) == 1


def test_full_config_parsed_once(monkeypatch):
    session = botocore.session.Session()
    parse_count = [0]
    lock = threading.Lock()

    def counting_load(path):
        with lock:
            parse_count[0] += 1
        time.sleep(0.02)
        return {'profiles': {}}

    monkeypatch.setattr(
        botocore.configloader, 'load_config', counting_load
    )

    with aggressive_switching():
        results = _run_concurrently(lambda idx: session.full_config, N_THREADS)

    assert parse_count[0] == 1, "config parsed more than once"
    assert len({id(r) for r in results}) == 1


def test_concurrent_create_client_no_deadlock_or_corruption(monkeypatch):
    # End-to-end: share one Session, create clients for many services from many
    # threads. Exercises the full re-entrant component graph (endpoint_resolver
    # -> data_loader, credential_provider -> config). A naive global lock would
    # deadlock here; cross-thread contamination would mismatch service/endpoint.
    monkeypatch.setenv('AWS_DEFAULT_REGION', 'us-east-1')
    monkeypatch.setenv('AWS_ACCESS_KEY_ID', 'test')
    monkeypatch.setenv('AWS_SECRET_ACCESS_KEY', 'test')

    session = botocore.session.Session()
    services = ['s3', 'ec2', 'dynamodb', 'sqs', 'sns', 'lambda', 'iam', 'sts']
    iterations = 15

    def worker(idx):
        for i in range(iterations):
            svc = services[(idx + i) % len(services)]
            client = session.create_client(svc, region_name='us-east-1')
            assert client.meta.endpoint_url
            assert client.meta.region_name
            prefix = client.meta.service_model.endpoint_prefix
            assert prefix in client.meta.endpoint_url
        return iterations

    with aggressive_switching():
        results = _run_concurrently(worker, N_THREADS)

    assert sum(results) == N_THREADS * iterations


def test_emitter_concurrent_register_keeps_all_handlers():
    # HierarchicalEmitter shares a handler trie across threads. The race is the
    # check-then-act node creation in append_item: if N threads register a
    # handler under the same not-yet-existing event path at the same instant,
    # an unlocked trie lets one node-creation clobber another and drop the
    # loser's handler. Each round, all threads register under a fresh shared
    # path, released together by a per-round barrier.
    emitter = HierarchicalEmitter()
    n_threads = 12
    n_rounds = 40
    handlers = [
        [
            (lambda r=r, t=t: (lambda **kw: (t, r)))()
            for r in range(n_rounds)
        ]
        for t in range(n_threads)
    ]
    round_barrier = threading.Barrier(n_threads)

    def worker(idx):
        for r in range(n_rounds):
            round_barrier.wait()
            emitter.register(f'round{r}.evt', handlers[idx][r])
        return n_rounds

    with aggressive_switching():
        _run_concurrently(worker, n_threads)

    for r in range(n_rounds):
        found = set(map(id, emitter._handlers.prefix_search(f'round{r}.evt')))
        for t in range(n_threads):
            assert id(handlers[t][r]) in found, (
                f"handler for thread {t} round {r} was lost -- "
                f"concurrent trie node creation raced"
            )
