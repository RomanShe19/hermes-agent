"""Closed ledger authority and token-guarded retry contracts."""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
import time
from types import SimpleNamespace

import pytest
import psutil

from hermes_cli.process_identity import worker_birth
from hermes_state import SessionDB
from hermes_state_runtime import RuntimeStoreError
from tools import async_delegation as ledger


def test_real_dispatch_uses_owner_receipt_before_scheduling(tmp_path, monkeypatch):
    import sqlite3
    import threading
    from contextlib import closing

    from agent import runtime_session_store
    from agent.runtime_session_store import RuntimeSessionStore
    from gateway.session_contract import SessionRef
    from gateway.session_worker import _claim
    from gateway.session_worker_delegation import worker_delegation_request
    from hermes_state_runtime import begin_runtime_epoch, register_worker_execution

    db = SessionDB(tmp_path / 'state.db')
    home = tmp_path / 'profile'
    home.mkdir()
    entered, release, first_callback, second_entered, second_callback = (threading.Event() for _ in range(5))
    callback_errors = []
    submitted = []
    original_submit = ThreadPoolExecutor.submit

    def observed_submit(pool, *args, **kwargs):
        future = original_submit(pool, *args, **kwargs)
        submitted.append(future)
        return future
    settled = threading.Event()
    first_id = None
    original_records = ledger._records

    process = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    epoch = begin_runtime_epoch(db, instance_id='dispatch-proof')
    db.create_session('parent', source='cli')
    with closing(sqlite3.connect(tmp_path / 'state.db')) as conn:
        ledger._initialize_schema(conn)
    authority = SimpleNamespace(db=db, epoch=epoch, profile_id='profile',
        _require_admission_open=lambda: None, sessions={'parent': object()},
        logical_owner=lambda session_id: session_id)
    actor = SimpleNamespace(profile_id='profile', subject='alice', capabilities={'worker:adopt'})
    connection = SimpleNamespace(authority=authority, actor=actor)
    ref = SessionRef('profile', 'parent')
    scope = dict(profile_id='profile', session_id='parent', execution_id='worker-proof', generation=0,
                 pid=process.pid, birth=worker_birth(psutil.Process(process.pid)), secret='private-proof-secret')
    claim = _claim(connection, ref, scope)
    register_worker_execution(db, epoch=epoch, execution_id='worker-proof', session_id='parent',
        generation=0, kind='compute', adoption_secret=claim)
    limits = [1, 1]
    import gateway.session_worker_child as worker_child
    monkeypatch.setattr(worker_child, 'delegation_limits', lambda *args: tuple(limits))

    def transport(method, **params):
        assert method == 'worker.persist'
        return asyncio.run(worker_delegation_request(connection, ref,
            params | {'epoch': epoch, 'pid': scope['pid'], 'birth': scope['birth']}))

    import asyncio
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from tools import async_delegation_worker as worker_adapter
    token = set_hermes_home_override(home)
    executor = None
    try:
        store = RuntimeSessionStore(transport, scope, tmp_path / 'outbox')
        original_apply = store._apply
        def observe_apply(operation, payload):
            result = original_apply(operation, payload)
            if operation == 'delegation.settle' and payload.get('delegation_id') == first_id:
                settled.set()
            return result
        store._apply = observe_apply
        monkeypatch.setattr(runtime_session_store, '_worker_process', True)
        monkeypatch.setattr(worker_adapter, 'is_worker_process', lambda: True)
        monkeypatch.setattr(worker_adapter, '_store', store)
        monkeypatch.setattr(worker_adapter, '_lock', __import__('threading').Lock())
        from tools.async_delegation_worker import WorkerDelegationLedger
        monkeypatch.setattr(ledger, 'worker_ledger', lambda: WorkerDelegationLedger(store))
        ledger._records = {}
        executor = ThreadPoolExecutor(max_workers=2)
        monkeypatch.setattr(ledger, '_get_executor', lambda count: executor)
        monkeypatch.setattr(ThreadPoolExecutor, 'submit', observed_submit)
        first = ledger.dispatch_async_delegation(goal='inert', context=None, toolsets=None, role='leaf',
            model=None, session_key='', parent_session_id='parent', runner=lambda: (entered.set(), release.wait(), {'status': 'completed'})[-1],
            max_async_children=2)
        assert first['status'] == 'dispatched'
        first_id = first['delegation_id']
        assert entered.wait(5)
        def observe_first_done(future):
            try:
                first_callback.set()
            except BaseException as exc:
                callback_errors.append(exc)
        submitted[0].add_done_callback(observe_first_done)
        # A terminal notice is not evidence that the executor has exited.
        ledger._finalize(first['delegation_id'], {'status': 'stalled', 'error': 'forced'}, 'stalled')
        with db._read_ctx() as conn:
            assert conn.execute('SELECT state FROM async_delegations WHERE delegation_id=?', (first['delegation_id'],)).fetchone()['state'] == 'stalled'
        third = ledger.dispatch_async_delegation(goal='still-held', context=None, toolsets=None, role='leaf',
            model=None, session_key='', parent_session_id='parent', runner=lambda: pytest.fail('held runner capacity was reused'),
            max_async_children=2)
        assert third['status'] == 'rejected'
        release.set()
        assert first_callback.wait(5)
        assert settled.wait(5)
        assert not callback_errors
        with db._read_ctx() as conn:
            assert conn.execute('SELECT COUNT(*) FROM worker_receipts').fetchone()[0] == 4
            row = conn.execute('SELECT state,completed_at,reservation_state FROM async_delegations WHERE delegation_id=?', (first['delegation_id'],)).fetchone()
            assert (row['state'], row['reservation_state']) == ('stalled', 'released')
            original_completed_at = row['completed_at']
        second = ledger.dispatch_async_delegation(goal='after-settlement', context=None, toolsets=None, role='leaf',
            model=None, session_key='', parent_session_id='parent',
            runner=lambda: (second_entered.set(), {'status': 'completed'})[-1], max_async_children=2)
        assert second['status'] == 'dispatched'
        assert second_entered.wait(5)
        submitted[1].add_done_callback(lambda future: second_callback.set())
        assert second_callback.wait(5)
        assert submitted[1].result(timeout=5) is None
        assert not callback_errors
        with db._read_ctx() as conn:
            assert conn.execute('SELECT COUNT(*) FROM async_delegations').fetchone()[0] == 2
            row = conn.execute('SELECT state,completed_at,reservation_state FROM async_delegations WHERE delegation_id=?', (first['delegation_id'],)).fetchone()
            assert (row['state'], row['completed_at'], row['reservation_state']) == ('stalled', original_completed_at, 'released')
        assert entered.is_set()
        assert store._apply('delegation.settle', {'delegation_id': first['delegation_id']})['value'] is False
        with db._read_ctx() as conn:
            assert conn.execute('SELECT COUNT(*) FROM worker_receipts').fetchone()[0] == 7
            assert conn.execute('SELECT COUNT(*) FROM async_delegations').fetchone()[0] == 2
        assert store.retry_pending() == []
        assert store._apply('delegation.dispatch', {
            'delegation_id': 'retry-new-id', 'task': {'goal': 'retry'},
            'dispatched_at': time.time(), 'parent_session_id': 'parent', 'session_key': '',
            'origin_ui_session_id': '', 'origin_session_id': ''})['value'] is True
        with db._read_ctx() as conn:
            assert conn.execute('SELECT COUNT(*) FROM async_delegations').fetchone()[0] == 3
            assert conn.execute('SELECT COUNT(*) FROM worker_receipts').fetchone()[0] == 9
    finally:
        release.set()
        if executor is not None:
            executor.shutdown(wait=True)
        reset_hermes_home_override(token)
        ledger._records = original_records
        if 'store' in locals():
            store.close()
        process.terminate()
        process.wait(timeout=5)
        db.close()


def test_worker_dispatch_is_bound_to_execution_and_cannot_replace_foreign_rows(tmp_path):
    from gateway.session_worker_delegation import worker_delegation_handlers
    db = SessionDB(tmp_path / 'state.db')
    db.create_session('parent', source='cli')
    db.create_session('other', source='cli')
    handlers = worker_delegation_handlers('worker-a', os.getpid(), worker_birth(psutil.Process()), limits=(10, 1))
    payload = {'delegation_id': 'deleg_owned', 'task': {'goal': 'inert'}, 'dispatched_at': time.time(),
               'parent_session_id': 'parent', 'session_key': '', 'origin_ui_session_id': '', 'origin_session_id': ''}
    def apply(name, payload, sid='parent', table=handlers):
        return db._execute_write(lambda conn: table[name](db, conn, sid, payload))
    try:
        from contextlib import closing
        import sqlite3
        with closing(sqlite3.connect(tmp_path / 'state.db')) as conn:
            ledger._initialize_schema(conn)
        apply('delegation.dispatch', payload)
        foreign = worker_delegation_handlers('worker-b', os.getpid(), worker_birth(psutil.Process()), limits=(10, 1))
        for sid, table in [('other', handlers), ('parent', foreign)]:
            with pytest.raises(RuntimeStoreError, match='permission_denied'):
                apply('delegation.read', {'delegation_id': 'deleg_owned'}, sid, table)
            with pytest.raises(RuntimeStoreError, match='permission_denied'):
                apply('delegation.dispatch', dict(payload, parent_session_id=sid), sid, table)
        with pytest.raises(RuntimeStoreError, match='permission_denied'):
            apply('delegation.dispatch', dict(payload, delegation_id='bad', session_key='foreign-route'))
        with pytest.raises(RuntimeStoreError, match='invalid_params'):
            apply('delegation.read', {'delegation_id': 'deleg_owned', 'sql': 'DELETE FROM sessions'})
        with db._read_ctx() as conn:
            assert conn.execute('SELECT COUNT(*) FROM async_delegations').fetchone()[0] == 1
    finally:
        db.close()


def test_worker_completion_claims_refund_and_preserve_terminal_result(tmp_path):
    from gateway.session_worker_delegation import worker_delegation_handlers
    db = SessionDB(tmp_path / 'state.db')
    db.create_session('parent', source='cli')
    handlers = worker_delegation_handlers('worker-a', os.getpid(), worker_birth(psutil.Process()), limits=(10, 1))
    def apply(name, **payload):
        return db._execute_write(lambda conn: handlers['delegation.' + name](db, conn, 'parent', payload))
    try:
        from contextlib import closing
        import sqlite3
        with closing(sqlite3.connect(tmp_path / 'state.db')) as conn:
            ledger._initialize_schema(conn)
        apply('dispatch', delegation_id='deleg_owned', task={'goal': 'inert'}, dispatched_at=time.time(),
              parent_session_id='parent', session_key='', origin_ui_session_id='', origin_session_id='')
        event = {'type': 'async_delegation', 'delegation_id': 'deleg_owned', 'parent_session_id': 'parent',
                 'session_key': '', 'origin_ui_session_id': '', 'origin_session_id': '', 'status': 'completed',
                 'completed_at': time.time(), 'summary': 'durable'}
        apply('complete', event=event, result={'summary': 'durable'})
        for index in range(10):
            token = f'claim-{index}'
            assert apply('claim', delegation_id='deleg_owned', claim_id=token)['value']
            assert not apply('ack', delegation_id='deleg_owned', claim_id='foreign')['value']
            assert apply('defer', delegation_id='deleg_owned', claim_id=token)['value']
        row = apply('read', delegation_id='deleg_owned')['value']
        assert row['delivery_attempts'] == 0 and row['delivery_state'] == 'pending'
        assert apply('claim', delegation_id='deleg_owned', claim_id='accepted')['value']
        assert apply('ack', delegation_id='deleg_owned', claim_id='accepted')['value']
        assert not apply('claim', delegation_id='deleg_owned', claim_id='late')['value']
        with pytest.raises(RuntimeStoreError, match='admission_conflict'):
            apply('complete', event=dict(event, summary='overwrite'), result={'summary': 'overwrite'})
        with db._read_ctx() as conn:
            row = conn.execute('SELECT result_json,delivery_state FROM async_delegations').fetchone()
            assert json.loads(row[0]) == {'summary': 'durable'} and row[1] == 'delivered'
    finally:
        db.close()
