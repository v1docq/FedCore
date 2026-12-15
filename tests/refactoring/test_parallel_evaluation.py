"""Exercise the actual Dask thread scheduler without starting a cluster."""
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from inspect import getattr_static
from threading import Barrier, Event, get_ident
from unittest.mock import Mock

import dask
import distributed
import pytest
from golem.core.adapter import IdentityAdapter
from golem.core.optimisers.fitness import SingleObjFitness
from golem.core.optimisers.graph import OptGraph, OptNode
from golem.core.optimisers.opt_history_objects.individual import Individual

from fedcore.interfaces.fedcore_dispatcher import FedcoreDispatcher
from fedcore.repository.initializer_industrial_models import FEDOT_METHOD_TO_REPLACE, FedcoreModels


def individual(name):
    return Individual(OptGraph(OptNode(name)))


def methods():
    return {key: getattr_static(*key) for key in FEDOT_METHOD_TO_REPLACE}


@pytest.fixture
def dispatcher(monkeypatch):
    # Also exercise two workers on CI machines reporting a single CPU.
    monkeypatch.setattr('golem.utilities.utilities.cpu_count', lambda: 2)
    return FedcoreDispatcher(adapter=IdentityAdapter(), n_jobs=2)


def test_threads_share_the_callers_adaptation_and_match_results_by_uid(dispatcher, monkeypatch):
    original = methods()
    caller = get_ident()
    install = FedcoreModels.setup_repository

    def install_on_caller(self):
        # Fail before a worker can block on the caller's lock.
        if get_ident() != caller:
            pytest.fail('A local worker tried to reinstall FEDOT')
        return install(self)

    monkeypatch.setattr(FedcoreModels, 'setup_repository', install_on_caller)
    barrier = Barrier(2, timeout=10)
    calls = []

    def objective(graph):
        calls.append((get_ident(), methods()))
        barrier.wait()
        return SingleObjFitness(float(graph.nodes[0].name))

    evaluate = dispatcher.dispatch(objective)
    first, second = individual('2'), individual('5')
    with FedcoreModels():
        adapted = methods()
        assert adapted != original
        assert evaluate([first, second]) == [second, first]
        assert methods() == adapted
    assert (first.fitness.value, second.fitness.value) == (2, 5)
    assert len(calls) == len({thread for thread, _ in calls}) == 2
    assert all(thread != caller and state == adapted for thread, state in calls)
    assert methods() == original


@pytest.mark.parametrize('error', [KeyboardInterrupt, CancelledError])
def test_worker_interruption_propagates_without_replay_and_dispatch_can_retry(dispatcher, error):
    original = methods()
    calls = []

    def objective(graph):
        calls.append(graph)
        if len(calls) == 1:
            raise error('interrupted')
        return SingleObjFitness(3)

    evaluate = dispatcher.dispatch(objective)
    item = individual('3')
    with pytest.raises(error, match='interrupted'):
        evaluate([item])
    assert len(calls) == 1 and not item.fitness.valid
    assert methods() == original
    assert evaluate([item]) == [item]
    assert len(calls) == 2 and item.fitness.value == 3
    assert methods() == original


@pytest.mark.parametrize('error', [TimeoutError, KeyboardInterrupt])
def test_client_interruption_drains_running_threads_and_rejects_late_tasks(
        dispatcher, monkeypatch, error):
    original = methods()
    started, cancelled = Event(), Event()
    pending = Future()
    pending.add_done_callback(lambda future: cancelled.set())
    client = Mock()
    monkeypatch.setattr(dispatcher, '_server_client', lambda: client)
    observations = []

    def objective(graph):
        started.set()
        observations.append((cancelled.wait(10), methods()))
        return SingleObjFitness(1)

    def interrupt(futures, timeout):
        assert started.wait(10)
        raise error('stop waiting')

    monkeypatch.setattr(distributed, 'wait', interrupt)
    with ThreadPoolExecutor(max_workers=1) as pool:
        def compute(tasks):
            running = pool.submit(tasks[0].compute, scheduler=dask.get)
            return [running, pending]

        client.compute.side_effect = compute
        with FedcoreModels():
            adapted = methods()
            with pytest.raises(error, match='stop waiting'):
                dispatcher.dispatch(objective)([individual('1'), individual('2')])
            assert observations == [(True, adapted)]
        assert methods() == original
        assert pending.cancelled()
        client.close.assert_not_called()
        client.gather.assert_not_called()
        late_task = client.compute.call_args.args[0][1]
        with pytest.raises(CancelledError):
            late_task.compute(scheduler=dask.get)
        assert len(observations) == 1


def test_failed_gather_does_not_repeat_completed_evaluations(dispatcher, monkeypatch):
    original = methods()
    calls = []
    client = Mock()

    def compute(tasks):
        futures = []
        for task in tasks:
            future = Future()
            future.set_result(task.compute(scheduler=dask.get))
            futures.append(future)
        return futures

    client.compute.side_effect = compute
    client.gather.side_effect = RuntimeError('lost connection')
    monkeypatch.setattr(dispatcher, '_server_client', lambda: client)
    monkeypatch.setattr(distributed, 'wait', lambda futures, timeout: None)

    def objective(graph):
        calls.append(graph.nodes[0].name)
        return SingleObjFitness(float(calls[-1]))

    evaluate = dispatcher.dispatch(objective)
    first, second = individual('2'), individual('5')
    with pytest.raises(RuntimeError, match='lost connection'):
        evaluate([first, second])
    assert sorted(calls) == ['2', '5']
    assert not first.fitness.valid and not second.fitness.valid
    assert methods() == original
    client.gather.side_effect = lambda futures: [future.result() for future in reversed(futures)]
    assert evaluate([first, second]) == [second, first]
    assert (first.fitness.value, second.fitness.value) == (2, 5)
    assert methods() == original
    client.close.assert_not_called()
