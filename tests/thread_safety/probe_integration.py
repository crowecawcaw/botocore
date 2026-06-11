"""End-to-end integration + deadlock probe.

This is the highest-fidelity test: it does what a real user does -- shares ONE
Session across many threads and concurrently creates clients. create_client
exercises the entire lazily-built component graph (data_loader, endpoint
resolver, credential provider, config store, event emitter copy), including the
re-entrant factory chains (endpoint_resolver -> data_loader) that a naive
single global lock would deadlock on.

We assert:
  1. No deadlock (a watchdog thread fails the run if it hangs).
  2. No exceptions from any worker.
  3. All clients are usable (have a populated meta / endpoint).

Run:  python probe_integration.py   (and under python3.14t)
"""

import os
import sys
import threading
import time

import botocore.session
from botocore.config import Config

from harness import aggressive_switching, gil_status

# Make sure no real credentials/network are needed: clients are created but we
# never call AWS. Region is forced so endpoint resolution has everything it
# needs locally.
os.environ.setdefault('AWS_DEFAULT_REGION', 'us-east-1')
os.environ.setdefault('AWS_ACCESS_KEY_ID', 'test')
os.environ.setdefault('AWS_SECRET_ACCESS_KEY', 'test')

SERVICES = ['s3', 'ec2', 'dynamodb', 'sqs', 'sns', 'lambda', 'iam', 'sts']
N_THREADS = 24
ITERATIONS = 20


def run(shared_session):
    errors = []
    err_lock = threading.Lock()
    created = [0]
    created_lock = threading.Lock()
    barrier = threading.Barrier(N_THREADS)

    def worker(idx):
        try:
            barrier.wait()
            for i in range(ITERATIONS):
                svc = SERVICES[(idx + i) % len(SERVICES)]
                client = shared_session.create_client(
                    svc,
                    region_name='us-east-1',
                    config=Config(retries={'max_attempts': 1}),
                )
                # Internal-consistency checks: a cross-thread contamination
                # bug (client built from another service's model, or a
                # half-built component) would surface as a mismatched service
                # name or a missing endpoint. We don't assert a hardcoded
                # region because some services (iam) are global (aws-global).
                assert client.meta.endpoint_url, "empty endpoint_url"
                assert client.meta.region_name, "empty region_name"
                got_svc = client.meta.service_model.endpoint_prefix
                # endpoint_url should contain the service's endpoint prefix,
                # proving the client wasn't assembled from another service's
                # model under concurrency.
                assert (
                    got_svc in client.meta.endpoint_url
                ), f"service/endpoint mismatch: {svc} {got_svc} {client.meta.endpoint_url}"
                with created_lock:
                    created[0] += 1
        except Exception as e:  # noqa: BLE001
            import traceback
            with err_lock:
                errors.append(traceback.format_exc())

    threads = [
        threading.Thread(target=worker, args=(i,)) for i in range(N_THREADS)
    ]

    # Watchdog: if the workers don't finish in time, we very likely deadlocked.
    deadlocked = [False]

    for t in threads:
        t.start()

    deadline = 60.0
    for t in threads:
        remaining = deadline - 0  # join with a per-thread cap
        t.join(timeout=deadline)
        if t.is_alive():
            deadlocked[0] = True
            break

    return {
        'deadlocked': deadlocked[0],
        'clients_created': created[0],
        'expected_clients': N_THREADS * ITERATIONS,
        'errors': errors[:5],
        'n_errors': len(errors),
    }


def main():
    print(f"=== create_client integration/deadlock probe [{gil_status()}] ===")
    # One session shared across all worker threads.
    session = botocore.session.Session()
    with aggressive_switching():
        result = run(session)

    ok = (
        not result['deadlocked']
        and result['n_errors'] == 0
        and result['clients_created'] == result['expected_clients']
    )
    for k, v in result.items():
        print(f"  {k}: {v}")
    print("RESULT:", "PASS" if ok else "FAIL")
    return ok


if __name__ == '__main__':
    ok = main()
    raise SystemExit(0 if ok else 1)
