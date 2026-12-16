import gc
import logging
import pathlib
import timeit
from concurrent.futures import CancelledError
from contextlib import nullcontext
from datetime import datetime
from typing import Optional, Tuple

import dask
from dask.threaded import get as threaded_get
from golem.core.optimisers.genetic.evaluation import MultiprocessingDispatcher
from golem.core.log import Log
from golem.core.optimisers.genetic.operators.operator import (
    EvaluationOperator,
    PopulationT,
)
from golem.core.optimisers.graph import OptGraph
from golem.core.optimisers.objective import ObjectiveFunction
from golem.core.optimisers.opt_history_objects.individual import GraphEvalResult
from golem.core.optimisers.timer import Timer
from golem.utilities.memory import MemoryAnalytics
from golem.utilities.utilities import determine_n_jobs
from joblib import wrap_non_picklable_objects
from fedcore.repository.initializer_industrial_models import FedcoreModels
from golem.core.optimisers.fitness import null_fitness


class FedcoreDispatcher(MultiprocessingDispatcher):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Evaluate individuals without valid fitness in parallel.
        self.n_jobs = determine_n_jobs(self._n_jobs, self.logger)
        self.is_singlethread_regime = self.n_jobs == 1

    def dispatch(
            self, objective: ObjectiveFunction, timer: Optional[Timer] = None
    ) -> EvaluationOperator:
        """Return handler to this object that hides all details
        and allows only to evaluate population with provided objective."""
        super().dispatch(objective, timer)
        def safe_evaluate_with_cache(individuals):
            if not individuals:
                self.logger.warning('Empty individuals list passed to evaluator')
                return []
            try:
                result = self.evaluate_with_cache(individuals)
            except BaseException:
                self._reset_eval_cache()
                raise
            if result is None:
                self.logger.error('evaluate_with_cache returned None, returning empty list')
                return []
            return result
        return safe_evaluate_with_cache

    @staticmethod
    def _server_client():
        try:
            from fedcore.architecture.abstraction.decorators import DaskServer
        except ImportError:
            # A local evaluation does not require the optional dashboard.
            return None
        server = getattr(DaskServer, '_instances', {}).get(DaskServer)
        return getattr(server, 'client', None)

    def _compute(self, tasks):
        client = self._server_client()
        if client is None:
            return list(dask.compute(*tasks, scheduler=threaded_get, num_workers=self.n_jobs))

        from distributed import wait
        futures = client.compute(tasks)
        try:
            wait(futures, timeout=300)
            return list(client.gather(futures))
        except BaseException:
            # Never rerun a partially executed training batch or close a borrowed client.
            for future in futures:
                try:
                    if not future.done():
                        future.cancel()
                except Exception as error:
                    self.logger.warning(f'Could not cancel Dask evaluation: {error}')
            raise

    def _multithread_eval(self, individuals_to_evaluate):
        if not individuals_to_evaluate:
            return []
        if self.is_singlethread_regime:
            return self._singlethread_eval(individuals_to_evaluate)

        with FedcoreModels.evaluation_batch() as batch:
            tasks = [self.multithread_eval_ind(ind.graph, ind.uid, batch)
                     for ind in individuals_to_evaluate]
            return self._compute(tasks)

    def _singlethread_eval(self, individuals_to_evaluate):
        log = Log().get_parameters()
        results = []
        for ind in individuals_to_evaluate:
            try:
                result = self.fedcore_evaluate_single(
                    self, graph=ind.graph, uid_of_individual=ind.uid, logs_initializer=log)
            except CancelledError:
                raise
            except Exception as error:
                self.logger.error(f'Failed to evaluate {ind.uid}: {error}')
                result = None
            results.append(result)
        return results

    def _evaluate_graph(self, domain_graph):
        try:
            fitness = self._objective_eval(domain_graph)

            if self._post_eval_callback:
                self._post_eval_callback(domain_graph)
            gc.collect()
        except CancelledError:
            raise
        except Exception as error:
            self.logger.warning(f'Exception during graph fitness eval: {error}')
            fitness = null_fitness()

        return fitness, domain_graph

    def _eval_at_least_one(self, individuals):
        if not individuals:
            self.logger.warning('_eval_at_least_one: No individuals provided')
            return []
        successful_evals = None
        for single_ind in individuals:
            try:
                evaluation_result = self.fedcore_evaluate_single(
                    self, graph=single_ind.graph, uid_of_individual=single_ind.uid, with_time_limit=False)
                if evaluation_result is None:
                    continue
                successful_evals = self.apply_evaluation_results(
                    [single_ind], [evaluation_result])
                if successful_evals:
                    break
            except CancelledError:
                raise
            except Exception:
                successful_evals = None
        return successful_evals if successful_evals is not None else []

    def apply_evaluation_results(self, individuals: PopulationT, evaluation_results) -> PopulationT:
        """Applies results of evaluation to the evaluated population.
        Excludes individuals that weren't evaluated."""
        if not evaluation_results:
            self.logger.warning(f'apply_evaluation_results: No evaluation results provided for {len(individuals)} individuals')
            return []
        
        valid_results = {}
        for res in evaluation_results:
            if res is None:
                continue
            if hasattr(res, 'key') or 'Delayed' in str(type(res)):
                self.logger.warning(f'apply_evaluation_results: Skipping Delayed object: {type(res)}')
                continue
            if not hasattr(res, 'uid_of_individual'):
                self.logger.warning(f'apply_evaluation_results: Result has no uid_of_individual: {type(res)}')
                continue
            fitness = getattr(res, 'fitness', None)
            if fitness is None or not fitness.valid:
                # A GraphEvalResult can exist after an objective failure while
                # carrying GOLEM null_fitness. Such a result is not a successful
                # evaluation and must never enter Pareto selection/history.
                self.logger.warning(f'apply_evaluation_results: Skipping invalid fitness for {res.uid_of_individual}')
                continue
            valid_results[res.uid_of_individual] = res
        
        if not valid_results:
            self.logger.error(f'apply_evaluation_results: All {len(evaluation_results)} results were None or invalid!')
            return []
        
        self.logger.info(f'apply_evaluation_results: {len(valid_results)} valid results out of {len(evaluation_results)} total')
        individuals_evaluated = []
        failed_uids = []
        for ind in individuals:
            if ind.uid not in valid_results:
                failed_uids.append(ind.uid)
                continue
            eval_res = valid_results[ind.uid]
            ind.set_evaluation_result(eval_res)
            individuals_evaluated.append(ind)
        
        if failed_uids:
            self.logger.warning(f'apply_evaluation_results: Failed to match {len(failed_uids)} individuals: {failed_uids[:3]}...')
        
        return individuals_evaluated

    def evaluate_population(self, individuals: PopulationT) -> PopulationT:
        individuals_to_evaluate, individuals_to_skip = self.split_individuals_to_evaluate(
            individuals)
        
        self.logger.info(f'evaluate_population: {len(individuals)} total, {len(individuals_to_evaluate)} to evaluate, {len(individuals_to_skip)} to skip')

        # Evaluate individuals without valid fitness in parallel.
        eval_res = self._multithread_eval(individuals_to_evaluate)
        individuals_evaluated = self.apply_evaluation_results(individuals_to_evaluate, eval_res)
        self.logger.info(f'evaluate_population: {len(individuals_evaluated)} individuals successfully evaluated')

        successful_evals = individuals_evaluated + individuals_to_skip
        self.population_evaluation_info(evaluated_pop_size=len(successful_evals), pop_size=len(individuals))

        # Already-valid individuals remain part of the population even when
        # no new evaluation is needed. Retry the original candidates only if
        # neither partition supplied a successful individual.
        if not successful_evals:
            successful_evals = self._eval_at_least_one(individuals)

        MemoryAnalytics.log(self.logger, additional_info='parallel evaluation of population',
                            logging_level=logging.INFO)
        
        if not self.is_singlethread_regime:
            gc.collect()
        
        if successful_evals is None:
            self.logger.error('evaluate_population returned None, returning empty list')
            return []
        
        return successful_evals

    def eval_ind(self, graph, uid_of_individual):
        if self.is_singlethread_regime:
            return self.singlethread_eval_ind(graph, uid_of_individual)
        else:
            return self.multithread_eval_ind(graph, uid_of_individual)

    @dask.delayed
    def multithread_eval_ind(self, graph, uid_of_individual, batch=None):
        scope = FedcoreModels.evaluation_worker(batch) if batch is not None else nullcontext()
        with scope:
            return self.__eval_ind(graph, uid_of_individual)

    def singlethread_eval_ind(self, graph, uid_of_individual):
        return self.__eval_ind(graph, uid_of_individual)

    def __eval_ind(self, graph, uid_of_individual):
        adapted_evaluate = self._adapter.adapt_func(self._evaluate_graph)
        start_time = timeit.default_timer()
        fitness, graph = adapted_evaluate(graph)
        end_time = timeit.default_timer()
        eval_time_iso = datetime.now().isoformat()
        eval_res = GraphEvalResult(
            uid_of_individual=uid_of_individual,
            fitness=fitness,
            graph=graph,
            metadata={
                'computation_time_in_seconds': end_time - start_time,
                'evaluation_time_iso': eval_time_iso})
        return eval_res

    @wrap_non_picklable_objects
    def fedcore_evaluate_single(self,
                                graph: OptGraph,
                                uid_of_individual: str,
                                with_time_limit: bool = True,
                                cache_key: Optional[str] = None,
                                logs_initializer: Optional[Tuple[int,
                                pathlib.Path]] = None) -> GraphEvalResult:
        graph = self.evaluation_cache.get(cache_key, graph)
        if logs_initializer is not None:
            # in case of multiprocessing run
            Log.setup_in_mp(*logs_initializer)
        return self.singlethread_eval_ind(graph, uid_of_individual)
