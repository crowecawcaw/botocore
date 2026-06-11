# Copyright 2025 Amazon.com, Inc. or its affiliates. All Rights Reserved.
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

import os
import sys

import pytest

from botocore.context import ClientContext, reset_context, set_context

# When BOTOCORE_AGGRESSIVE_THREAD_SWITCHING is set (the no-GIL CI job sets it),
# force a very small thread-switch interval for the whole suite. This widens
# any race window the existing tests happen to exercise, turning the ordinary
# suite into a passive concurrency test when run under the free-threaded build.
if os.environ.get('BOTOCORE_AGGRESSIVE_THREAD_SWITCHING', '') not in (
    '',
    '0',
    'false',
    'False',
):
    sys.setswitchinterval(1e-6)


@pytest.fixture
def client_context():
    ctx = ClientContext()
    token = set_context(ctx)
    yield ctx
    reset_context(token)
