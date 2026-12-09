# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import contextlib
import os
import sys
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.multiprocessing as mp
import kaiwu as kw
import kaiwu.common
from kaiwu.torch_plugin import BoltzmannMachine
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trainer import Trainer
from saver import Saver
from data_loader import CSVDataset
kw.common.set_log_level('ERROR')
torch.cuda.is_available = lambda : False
(NUM_VISIBLE, NUM_HIDDEN) = (128, 32)
(MAX_STEPS, BATCH, NUM_PROC) = (101, 15, 8)

class GibbsSolver:

    def __init__(self, size_limit=10, num_steps=100, rand_seed=1234):
        self.size_limit = size_limit
        self.num_steps = num_steps
        self.rng = np.random.default_rng(rand_seed)

    def solve(self, matrix):
        M = np.asarray(matrix, dtype=np.float64)
        n = M.shape[0] - 1
        J = 0.5 * (M[:-1, :-1] + M[:-1, :-1].T)
        s = self.rng.choice([-1.0, 1.0], size=(self.size_limit, n + 1))
        s[:, -1] = 1.0
        for _ in range(self.num_steps):
            for i in self.rng.permutation(n):
                f = s[:, :n] @ J[i] - J[i, i] * s[:, i] + M[i, -1]
                p1 = 1.0 / (1.0 + np.exp(-4.0 * f))
                s[:, i] = np.where(self.rng.random(self.size_limit) < p1, 1.0, -1.0)
            s[:, -1] = 1.0
        return s

class TabuSolver:

    def __init__(self, size_limit=10, max_iter=200):
        self.size_limit = size_limit
        self.max_iter = max_iter

    def solve(self, matrix):
        return kw.classical.TabuSearchOptimizer(self.max_iter, size_limit=self.size_limit).solve(matrix)

def make_worker(arm, seed):
    if arm == 'sa':
        return kw.classical.SimulatedAnnealingOptimizer(initial_temperature=100, alpha=0.9, cutoff_temperature=0.01, iterations_per_t=200, size_limit=10, rand_seed=seed)
    if arm == 'fastsa':
        from optimizers import FastSAOptimizer
        return FastSAOptimizer(size_limit=10, rand_seed=seed, initial_temperature=100.0, alpha=0.9, cutoff_temperature=0.05, iterations_per_t=2, thread_num=0, matrix_mode='auto')
    if arm == 'gibbs':
        return GibbsSolver(size_limit=10, num_steps=100, rand_seed=seed)
    if arm == 'tabu':
        return TabuSolver(size_limit=10, max_iter=200)
    raise ValueError(arm)

def train_arm(arm, seed=10, out_root='test'):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mp.set_start_method('spawn', force=True)
    z = np.load('data_input/z_128_100.npy').astype(np.float32)
    dataset = CSVDataset(z)
    loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH, shuffle=True)
    worker = make_worker(arm, seed=seed * 100)
    save_path = os.path.join(out_root, f'opt_train_{arm}')
    saver = Saver(log_path=save_path)
    trainer = Trainer(loader, saver, worker, num_visible=NUM_VISIBLE, num_hidden=NUM_HIDDEN, num_output=0)
    trainer.set_learning_parameters(0.02, 0.01, 0.0)
    trainer.set_cost_parameter(alpha=0.5, beta=10)
    old_show = plt.show
    plt.show = lambda *a, **k: plt.close('all')
    try:
        t0 = time.time()
        trainer.train(max_steps=MAX_STEPS, save_path=save_path, num_processes=NUM_PROC)
        dt = time.time() - t0
    finally:
        plt.show = old_show
    model = trainer.bm_net.eval()
    torch.save(model, os.path.join(save_path, 'rbm_model100.pth'))
    loss = np.array(saver.loss_list) if hasattr(saver, 'loss_list') else np.array([])
    np.savez(os.path.join(save_path, 'train_log.npz'), loss=loss, wallclock=dt, arm=arm)
    print(f'[{arm}] trained in {dt:.0f}s -> {save_path}')
    return model
if __name__ == '__main__':
    arms = sys.argv[1:] or ['sa', 'fastsa', 'gibbs']
    for arm in arms:
        ckpt = f'test/opt_train_{arm}/rbm_model100.pth'
        if os.path.exists(ckpt):
            print(f'[{arm}] checkpoint exists, skip')
            continue
        train_arm(arm)
