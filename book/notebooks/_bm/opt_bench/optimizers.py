# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import math
import numpy as np
import torch
try:
    from fastsa_c import simulated_annealing_dense_c, simulated_annealing_c
    FASTSA_AVAILABLE = True
    FASTSA_IMPORT_ERROR = None
except Exception as exc:
    FASTSA_AVAILABLE = False
    FASTSA_IMPORT_ERROR = repr(exc)
    simulated_annealing_dense_c = None
    simulated_annealing_c = None

def auto_temperature(ising_mat):
    ising_mat = np.asarray(ising_mat, dtype=np.float64)
    if not np.any(ising_mat):
        return (1.0, 0.01)
    max_abs_bias = np.max(np.sum(np.abs(ising_mat), axis=1))
    min_abs_bias_vec = np.min(np.abs(ising_mat[ising_mat != 0]))
    hot_temp = max_abs_bias / np.log(2)
    cold_temp = min_abs_bias_vec / np.log(np.sum(min_abs_bias_vec == np.min(min_abs_bias_vec)) / 0.01)
    return (hot_temp, cold_temp)

def make_beta_schedule(ising_mat, initial_temperature, cutoff_temperature, alpha):
    if initial_temperature is None or cutoff_temperature is None:
        (est_hot, est_cold) = auto_temperature(ising_mat)
        initial_temperature = est_hot if initial_temperature is None else initial_temperature
        cutoff_temperature = est_cold if cutoff_temperature is None else cutoff_temperature
    if not np.isfinite(initial_temperature) or initial_temperature <= 0 or (not np.isfinite(cutoff_temperature)) or (cutoff_temperature <= 0):
        raise ValueError('temperatures must be finite and positive')
    num_iter = max(0, math.ceil(np.log(cutoff_temperature / initial_temperature) / np.log(alpha)))
    return np.geomspace(1.0 / initial_temperature, 1.0 / cutoff_temperature, num=num_iter)

class FastSAOptimizer:
    name = 'fastsa'

    def __init__(self, size_limit=100, initial_temperature=100.0, alpha=0.9, cutoff_temperature=0.01, iterations_per_t=200, rand_seed=None, thread_num=0, matrix_mode='auto', proposal='Metropolis'):
        if not FASTSA_AVAILABLE:
            raise ImportError('fastsa_c is not compiled; run python setup_fastsa.py build_ext --inplace in opt_bench/ first. Original error: ' + str(FASTSA_IMPORT_ERROR))
        if matrix_mode not in ('sparse', 'dense', 'auto'):
            raise ValueError("matrix_mode must be 'sparse', 'dense' or 'auto'")
        if proposal not in ('Metropolis', 'Gibbs'):
            raise ValueError("proposal must be 'Metropolis' or 'Gibbs'")
        self.size_limit = int(size_limit)
        self.initial_temperature = initial_temperature
        self.alpha = alpha
        self.cutoff_temperature = cutoff_temperature
        self.iterations_per_t = int(iterations_per_t)
        self.rand_seed = rand_seed
        self.thread_num = thread_num
        self.matrix_mode = matrix_mode
        self.proposal = proposal
        self.matrix = None
        self.last_energies = None

    def set_matrix(self, matrix):
        self.matrix = np.asarray(matrix, dtype=np.float64)

    def solve(self, ising_matrix=None, init_solution=None, rand_seed=None):
        if ising_matrix is not None:
            self.set_matrix(ising_matrix)
        if self.matrix is None:
            raise ValueError('ising_matrix must be provided')
        matrix_size = self.matrix.shape[0]
        num_var = matrix_size - 1
        num_reads = self.size_limit
        seed = self.rand_seed if rand_seed is None else rand_seed
        rng = np.random.default_rng(seed)
        kernel_seed = int(rng.integers(1, 2 ** 31)) if seed is None else int(seed) % 2 ** 31
        if init_solution is None:
            init = rng.integers(0, 2, (num_reads, num_var), dtype=np.int8) * 2 - 1
        else:
            init = np.asarray(init_solution)
            if init.ndim == 1:
                init = np.broadcast_to(init, (num_reads, num_var))
            init = np.array(init, dtype=np.int8, order='C', copy=True)
        schedule = make_beta_schedule(self.matrix, self.initial_temperature, self.cutoff_temperature, self.alpha)
        neg_matrix = -np.ascontiguousarray(self.matrix, dtype=np.float64)
        if self.matrix_mode in ('dense', 'auto'):
            (result, energies) = simulated_annealing_dense_c(neg_matrix, self.iterations_per_t, schedule, kernel_seed, init, self.thread_num, adaptive=self.matrix_mode == 'auto')
        else:
            linear = np.zeros(num_var)
            (cs, ce, cw) = ([], [], [])
            for i in range(num_var):
                linear[i] = neg_matrix[i, num_var] + neg_matrix[num_var, i]
            for i in range(num_var):
                for j in range(i):
                    w = neg_matrix[i, j] + neg_matrix[j, i]
                    if w != 0:
                        cs.append(i)
                        ce.append(j)
                        cw.append(w)
            (result, energies) = simulated_annealing_c(num_reads, linear, cs, ce, cw, self.iterations_per_t, schedule, kernel_seed, init, True, self.proposal, None, self.thread_num)
        self.last_energies = np.asarray(energies)
        result = np.concatenate([np.asarray(result, dtype=np.int8), np.ones((result.shape[0], 1), dtype=np.int8)], axis=1)
        return result

class SolveArm:
    supports_fresh_seed = True
    rebuild = True

    def __init__(self, name, size_limit=100, seed=1234, rebuild=None, **kwargs):
        self.name = name
        self.size_limit = size_limit
        self.seed = seed
        if rebuild is not None:
            self.rebuild = rebuild
        self.kwargs = kwargs
        self._cache = {}

    def _worker(self, call_idx):
        seed = None if self.seed is None else self.seed + (call_idx if self.rebuild else 0)
        key = (self.name, seed)
        if key not in self._cache:
            self._cache[key] = self._build(seed)
        return self._cache[key]

    def _build(self, seed):
        raise NotImplementedError

    def draw(self, model, call_idx=0):
        worker = self._worker(call_idx)
        sol = model.sample(worker)
        return sol.detach().cpu().numpy()

class SAFixedArm(SolveArm):
    name = 'sa_fixed'
    rebuild = False

    def _build(self, seed):
        import kaiwu as kw
        import kaiwu.common
        return kw.classical.SimulatedAnnealingOptimizer(initial_temperature=self.kwargs.get('initial_temperature', 100.0), alpha=self.kwargs.get('alpha', 0.9), cutoff_temperature=self.kwargs.get('cutoff_temperature', 0.01), iterations_per_t=self.kwargs.get('iterations_per_t', 200), size_limit=self.size_limit, rand_seed=seed if seed is not None else 1234)

class SAFreshArm(SAFixedArm):
    name = 'sa_fresh'
    rebuild = True

class FastSAArm(SolveArm):
    name = 'fastsa'

    def _build(self, seed):
        return FastSAOptimizer(size_limit=self.size_limit, initial_temperature=self.kwargs.get('initial_temperature', 100.0), alpha=self.kwargs.get('alpha', 0.9), cutoff_temperature=self.kwargs.get('cutoff_temperature', 0.01), iterations_per_t=self.kwargs.get('iterations_per_t', 200), rand_seed=seed, thread_num=self.kwargs.get('thread_num', 0), matrix_mode=self.kwargs.get('matrix_mode', 'auto'), proposal=self.kwargs.get('proposal', 'Metropolis'))

class FastSAColdArm(FastSAArm):
    name = 'fastsa_cold'

    def _build(self, seed):
        kw = dict(self.kwargs)
        kw['cutoff_temperature'] = 0.01
        return FastSAOptimizer(size_limit=self.size_limit, rand_seed=seed, thread_num=kw.get('thread_num', 0), matrix_mode=kw.get('matrix_mode', 'auto'), initial_temperature=kw.get('initial_temperature', 100.0), alpha=kw.get('alpha', 0.9), cutoff_temperature=kw['cutoff_temperature'], iterations_per_t=kw.get('iterations_per_t', 200))

class FastSAWarmArm(FastSAArm):
    name = 'fastsa_warm'

    def _build(self, seed):
        kw = dict(self.kwargs)
        return FastSAOptimizer(size_limit=self.size_limit, rand_seed=seed, thread_num=kw.get('thread_num', 0), matrix_mode=kw.get('matrix_mode', 'auto'), initial_temperature=kw.get('initial_temperature', 100.0), alpha=kw.get('alpha', 0.9), cutoff_temperature=kw.get('cutoff_warm', 0.5), iterations_per_t=kw.get('iterations_per_t', 200))

class FastSAFastArm(FastSAArm):
    name = 'fastsa_fast'

    def _build(self, seed):
        kw = dict(self.kwargs)
        return FastSAOptimizer(size_limit=self.size_limit, rand_seed=seed, thread_num=kw.get('thread_num', 0), matrix_mode=kw.get('matrix_mode', 'auto'), initial_temperature=kw.get('initial_temperature', 100.0), alpha=kw.get('alpha', 0.9), cutoff_temperature=kw.get('cutoff_fast', 0.05), iterations_per_t=kw.get('sweeps_fast', 2))

class TabuArm(SolveArm):
    name = 'tabu'
    rebuild = False

    def _build(self, seed):
        import kaiwu as kw
        import kaiwu.common
        if seed is not None:
            np.random.seed(seed % 2 ** 31)
        return kw.classical.TabuSearchOptimizer(self.kwargs.get('max_iter', 200), size_limit=self.size_limit)

class GibbsArm:
    name = 'gibbs'
    supports_fresh_seed = False

    def __init__(self, size_limit=100, num_steps=100, seed=1234):
        self.size_limit = size_limit
        self.num_steps = num_steps
        self.seed = seed

    def draw(self, model, call_idx=0):
        if self.seed is not None:
            torch.manual_seed(self.seed + call_idx)
        s = model.gibbs_sample(num_steps=self.num_steps, num_sample=self.size_limit)
        return s.detach().cpu().numpy()

def build_arms(size_limit=100, seed=1234, **kwargs):
    return [SAFixedArm('sa_fixed', size_limit=size_limit, seed=seed, **kwargs), SAFreshArm('sa_fresh', size_limit=size_limit, seed=seed, **kwargs), FastSAColdArm('fastsa_cold', size_limit=size_limit, seed=seed, **kwargs), FastSAWarmArm('fastsa_warm', size_limit=size_limit, seed=seed, **kwargs), FastSAFastArm('fastsa_fast', size_limit=size_limit, seed=seed, **kwargs), TabuArm('tabu', size_limit=size_limit, seed=seed, **kwargs), GibbsArm(size_limit=size_limit, num_steps=kwargs.get('gibbs_steps', 100), seed=seed)]
