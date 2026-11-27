"""Ledger retry durability shares the worker sequence and epoch boundary."""
from contextlib import closing
import os
import sqlite3
import time

import psutil
import pytest

from hermes_cli.process_identity import worker_birth
from agent.runtime_session_store import RuntimeSessionStore
from hermes_state import SessionDB
from hermes_state_runtime import (RuntimeStoreError, begin_runtime_epoch, register_worker_execution,
                                  adopt_worker_execution, mutate_worker_execution)
from tools.async_delegation import _initialize_schema


def test_lost_ack_reopens_owner_and_replays_same_ledger_receipt(tmp_path):
    from gateway.session_worker_delegation import persist_worker_delegation
    path = tmp_path / 'state.db'
    db = SessionDB(path)
    db.create_session('parent', source='cli')
    epoch = begin_runtime_epoch(db, instance_id='first')
    with closing(sqlite3.connect(path)) as conn:
        _initialize_schema(conn)
    register_worker_execution(db, epoch=epoch, execution_id='worker', session_id='parent',
                              generation=0, kind='compute', adoption_secret='private')
    scope = dict(epoch=epoch, execution_id='worker', session_id='parent', generation=0,
                 pid=os.getpid(), birth=worker_birth(psutil.Process()))
    lost = [True]
    def rpc(method, **params):
        assert method == 'worker.persist'
        pid, birth = params.pop('pid'), params.pop('birth')
        result = persist_worker_delegation(db, **params, worker_pid=pid, worker_birth=birth, limits=(10, 1))
        if lost.pop() if lost else False:
            raise TimeoutError('lost_ack')
        return result
    store = RuntimeSessionStore(rpc, scope, tmp_path / 'outbox')
    try:
        payload = dict(delegation_id='deleg_owned', task={'goal': 'inert'}, dispatched_at=time.time(),
                       parent_session_id='parent', session_key='', origin_ui_session_id='', origin_session_id='')
        with pytest.raises(TimeoutError, match='lost_ack'):
            store._apply('delegation.dispatch', payload)
        db.close()
        db = SessionDB(path)
        replacement = begin_runtime_epoch(db, instance_id='second')
        with pytest.raises(RuntimeStoreError, match='stale_epoch'):
            store.retry_pending()
        adopted = adopt_worker_execution(db, epoch=replacement, execution_id='worker', session_id='parent',
                                          generation=0, adoption_secret='private')
        store.adopt(adopted['owner_epoch'])
        assert store.retry_pending() == [{'value': True}]
        # Transcript operations and ledger operations cannot consume the same sequence twice.
        mutate_worker_execution(db, epoch=replacement, execution_id='worker', session_id='parent', generation=0,
                                sequence=2, operation='transcript.append', payload={'messages': [{'role': 'user', 'content': 'one'}]})
        with pytest.raises(RuntimeStoreError, match='admission_conflict'):
            persist_worker_delegation(db, epoch=replacement, execution_id='worker', session_id='parent', generation=0,
                sequence=2, operation='delegation.read', payload={'delegation_id': 'deleg_owned'},
                worker_pid=os.getpid(), worker_birth=scope['birth'], limits=(10, 1))
        with db._read_ctx() as conn:
            assert conn.execute('SELECT COUNT(*) FROM async_delegations').fetchone()[0] == 1
            assert conn.execute('SELECT COUNT(*) FROM worker_receipts').fetchone()[0] == 2
    finally:
        store.close()
        db.close()


def test_receipt_fences_wrong_session_generation_and_owner_epoch(tmp_path):
    from gateway.session_worker_delegation import persist_worker_delegation
    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('parent', source='cli')
        db.create_session('foreign', source='cli')
        epoch = begin_runtime_epoch(db, instance_id='first')
        register_worker_execution(db, epoch=epoch, execution_id='worker', session_id='parent',
                                  generation=0, kind='compute', adoption_secret='private')
        scope = dict(epoch=epoch, execution_id='worker', session_id='parent', generation=0,
            sequence=1, operation='delegation.read', payload={'delegation_id': 'none'},
            worker_pid=os.getpid(), worker_birth=worker_birth(psutil.Process()))
        for override, error in [({'session_id': 'foreign'}, 'permission_denied'),
                                ({'generation': 1}, 'stale_generation'),
                                ({'epoch': epoch + 1}, 'stale_epoch'),
                                ({'operation': 'execute_sql'}, 'invalid_params')]:
            with pytest.raises(RuntimeStoreError, match=error):
                persist_worker_delegation(db, **(scope | override))
        with db._read_ctx() as conn:
            assert conn.execute('SELECT COUNT(*) FROM worker_receipts').fetchone()[0] == 0
    finally:
        db.close()


def test_dispatch_slot_grouping_is_limited_to_verified_execution(tmp_path):
    from gateway.session_worker_delegation import persist_worker_delegation

    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('parent', source='cli')
        db.create_session('other-parent', source='cli')
        epoch = begin_runtime_epoch(db, instance_id='owner')
        with closing(sqlite3.connect(tmp_path / 'state.db')) as conn:
            _initialize_schema(conn)
        for execution, sid in (('worker-a', 'parent'), ('worker-b', 'other-parent')):
            register_worker_execution(db, epoch=epoch, execution_id=execution, session_id=sid,
                                      generation=0, kind='compute', adoption_secret='private-' + execution)
        common = dict(epoch=epoch, session_id='parent', generation=0, operation='delegation.dispatch',
                      worker_pid=os.getpid(), worker_birth=worker_birth(psutil.Process()), limits=(1, 1))
        payload = dict(delegation_id='owner-a', task={'goal': 'inert'}, dispatched_at=time.time(),
                       parent_session_id='parent', session_key='', origin_ui_session_id='',
                       origin_session_id='', slot_key='shared-call')
        assert persist_worker_delegation(db, **(common | {'execution_id': 'worker-a', 'sequence': 1,
            'payload': payload})) == {'value': True}
        assert persist_worker_delegation(db, **(common | {'execution_id': 'worker-a', 'sequence': 2,
            'payload': payload | {'delegation_id': 'owner-a-unit-2'}})) == {'value': True}
        foreign_payload = payload | {'delegation_id': 'owner-b', 'parent_session_id': 'other-parent',
            'task': {'goal': 'foreign'}}
        foreign_payload.update(session_key='', origin_ui_session_id='', origin_session_id='')
        foreign = persist_worker_delegation(db, **(common | {'execution_id': 'worker-b',
            'session_id': 'other-parent', 'sequence': 1, 'payload': foreign_payload}))
        assert foreign == {'value': False}
        with db._read_ctx() as conn:
            rows = conn.execute('''SELECT delegation_id,owner_execution_id,capacity_slot
                FROM async_delegations ORDER BY delegation_id''').fetchall()
            assert [(row['delegation_id'], row['owner_execution_id'], row['capacity_slot']) for row in rows] == [
                ('owner-a', 'worker-a', 'shared-call'), ('owner-a-unit-2', 'worker-a', 'shared-call')]
            assert conn.execute('SELECT COUNT(*) FROM worker_receipts').fetchone()[0] == 3
        assert persist_worker_delegation(db, **(common | {'execution_id': 'worker-b',
            'session_id': 'other-parent', 'sequence': 1, 'payload': foreign_payload})) == foreign
    finally:
        db.close()


def test_dispatch_receipt_acceptance_is_explicit_and_policy_bounded(tmp_path):
    from gateway.session_worker_delegation import persist_worker_delegation
    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('parent', source='cli')
        epoch = begin_runtime_epoch(db, instance_id='owner')
        with closing(sqlite3.connect(tmp_path / 'state.db')) as conn:
            _initialize_schema(conn)
        register_worker_execution(db, epoch=epoch, execution_id='worker', session_id='parent',
                                  generation=0, kind='compute', adoption_secret='private')
        common = dict(epoch=epoch, execution_id='worker', session_id='parent', generation=0,
                      operation='delegation.dispatch', worker_pid=os.getpid(),
                      worker_birth=worker_birth(psutil.Process()), limits=(1, 1))
        payload = dict(delegation_id='bounded', task={'goal': 'inert'}, dispatched_at=time.time(),
                       parent_session_id='parent', session_key='', origin_ui_session_id='', origin_session_id='')
        accepted = persist_worker_delegation(db, **(common | {'sequence': 1, 'payload': payload}))
        assert accepted == {'value': True}
        refused = persist_worker_delegation(db, **(common | {'sequence': 2, 'payload': payload | {'delegation_id': 'over-cap'}}))
        assert refused == {'value': False}
        with db._read_ctx() as conn:
            assert [row[0] for row in conn.execute('SELECT delegation_id FROM async_delegations').fetchall()] == ['bounded']
            assert conn.execute('SELECT COUNT(*) FROM worker_receipts').fetchone()[0] == 2
        assert persist_worker_delegation(db, **(common | {'sequence': 2, 'payload': payload | {'delegation_id': 'over-cap'}})) == refused
    finally:
        db.close()


def test_remote_dispatch_recovers_verified_dead_owner_but_preserves_terminal_result(tmp_path):
    import subprocess
    import sys
    from gateway.session_worker_delegation import persist_worker_delegation

    path = tmp_path / 'state.db'
    db = SessionDB(path)
    try:
        db.create_session('parent', source='cli')
        db.create_session('successor', source='cli')
        epoch = begin_runtime_epoch(db, instance_id='owner')
        with closing(sqlite3.connect(path)) as conn:
            _initialize_schema(conn)
        for execution, session in (('holder', 'parent'), ('successor', 'successor')):
            register_worker_execution(db, epoch=epoch, execution_id=execution, session_id=session,
                                      generation=0, kind='compute', adoption_secret='private-' + execution)
        holder = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
        assert holder.pid
        try:
            holder_birth = worker_birth(psutil.Process(holder.pid))
            common = dict(epoch=epoch, generation=0, operation='delegation.dispatch', limits=(1, 1))
            def dispatch(execution, session, sequence, delegation_id, pid, birth):
                payload = {'delegation_id': delegation_id, 'task': {'goal': 'inert'},
                    'dispatched_at': time.time(), 'parent_session_id': session, 'session_key': '',
                    'origin_ui_session_id': '', 'origin_session_id': ''}
                return persist_worker_delegation(db, **(common | {'execution_id': execution,
                    'session_id': session, 'sequence': sequence, 'worker_pid': pid,
                    'worker_birth': birth, 'payload': payload}))
            assert dispatch('holder', 'parent', 1, 'dead-owner', holder.pid, holder_birth) == {'value': True}
            with closing(sqlite3.connect(path)) as conn:
                conn.execute("UPDATE async_delegations SET dispatched_at=0,updated_at=0 WHERE delegation_id='dead-owner'")
                conn.commit()
            with db._read_ctx() as conn:
                timestamps = conn.execute("SELECT dispatched_at,updated_at FROM async_delegations WHERE delegation_id='dead-owner'").fetchone()
                assert tuple(timestamps) == (0.0, 0.0)
            assert dispatch('successor', 'successor', 1, 'blocked-live', os.getpid(), worker_birth(psutil.Process())) == {'value': False}
            event = {'type': 'async_delegation', 'delegation_id': 'dead-owner', 'status': 'completed',
                'completed_at': time.time(), 'parent_session_id': 'parent', 'session_key': '',
                'origin_ui_session_id': '', 'origin_session_id': '', 'summary': 'preserved'}
            assert persist_worker_delegation(db, epoch=epoch, execution_id='holder', session_id='parent',
                generation=0, sequence=2, operation='delegation.complete',
                payload={'event': event, 'result': {'summary': 'preserved'}}, worker_pid=holder.pid,
                worker_birth=holder_birth, limits=(1, 1)) == {'value': None}
            holder.kill()
            holder.wait(timeout=10)
            assert holder.poll() is not None
            assert dispatch('successor', 'successor', 2, 'after-death', os.getpid(), worker_birth(psutil.Process())) == {'value': True}
            with db._read_ctx() as conn:
                rows = {r['delegation_id']: r for r in conn.execute(
                    'SELECT delegation_id,state,reservation_state,event_json FROM async_delegations')}
                assert rows['dead-owner']['state'] == 'completed'
                assert rows['dead-owner']['reservation_state'] == 'released'
                assert 'preserved' in rows['dead-owner']['event_json']
                assert rows['after-death']['reservation_state'] == 'held'
                assert conn.execute('SELECT COUNT(*) FROM worker_receipts').fetchone()[0] == 4
        finally:
            if holder.poll() is None:
                holder.kill()
                holder.wait(timeout=10)
    finally:
        db.close()
