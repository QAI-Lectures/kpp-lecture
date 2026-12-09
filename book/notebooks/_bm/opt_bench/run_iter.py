# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import os
import sys
import time
import numpy as np
import torch
import torch.multiprocessing as mp
import kaiwu as kw
import kaiwu.common
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trainer import Trainer
from saver import Saver
from data_loader import CSVDataset
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from optimizers import FastSAOptimizer
kw.common.set_log_level('ERROR')
torch.cuda.is_available = lambda : False
(NUM_VISIBLE, NUM_HIDDEN) = (128, 32)
(MAX_STEPS, BATCH, NUM_PROC) = (101, 15, 8)
(N_RAW, TOP_K, ROUNDS) = (1000, 100, 3)

def make_fastsa(seed, size_limit):
    return FastSAOptimizer(size_limit=size_limit, rand_seed=seed, initial_temperature=100.0, alpha=0.9, cutoff_temperature=0.05, iterations_per_t=2, thread_num=0, matrix_mode='auto')

def sample_unique(model, n_raw=N_RAW, seed=0):
    chunks = []
    for i in range(n_raw // 100):
        s = np.asarray(make_fastsa(seed * 1000 + i, 100).solve(model.get_ising_matrix()))
        chunks.append((s[:, :160] + 1) / 2)
    x_full = np.vstack(chunks)
    z = x_full[:, :NUM_VISIBLE]
    (z_uniq, idx) = np.unique(z, axis=0, return_index=True)
    return (z_uniq.astype(np.float64), x_full[idx])

def train_on(train_data, save_path, seed=10, arm='fastsa'):
    ckpt = os.path.join(save_path, 'rbm_model100.pth')
    if os.path.exists(ckpt):
        return torch.load(ckpt, weights_only=False).eval()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    torch.manual_seed(seed)
    np.random.seed(seed)
    mp.set_start_method('spawn', force=True)
    from train_arms import make_worker
    dataset = CSVDataset(np.asarray(train_data, dtype=np.float32))
    loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH, shuffle=True)
    worker = make_worker(arm, seed=seed * 100)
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
    torch.save(model, ckpt)
    print(f'[train] {save_path} in {dt:.0f}s')
    return model

def hamiltonian(model, x_full):
    with torch.no_grad():
        return model(torch.FloatTensor(np.asarray(x_full, dtype=np.float32))).numpy()

def pairwise_hamming(z):
    from metrics import pairwise_hamming as ph
    return float(ph(z))

def main(out_path='test/opt_iter_fastsa.npz'):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'augment_score'))
    import run_augment_score as R
    chain = R.ScoreChain(os.environ.get('GARDN_REPO', ''), folds=('93', '74'))
    z0 = np.load('data_input/z_128_100.npy').astype(np.float64)
    om93 = float(chain.on_value(z0, fold='93').mean())
    om74 = float(chain.on_value(z0, fold='74').mean())
    print(f'origin fold93 {om93:.4f} | fold74 {om74:.4f}')
    (records, store) = ([], {})
    train_z = z0.copy()
    prev_top = None
    for r in range(1, ROUNDS + 1):
        t0 = time.time()
        if r == 1:
            model = train_on(z0, 'test/opt_train_fastsa', seed=10)
        else:
            model = train_on(train_z, f'test/opt_iter_fastsa_r{r}', seed=10 + r)
        (z, x) = sample_unique(model, seed=100 + r)
        E = hamiltonian(model, x)
        s93 = chain.on_value(z, fold='93')
        s74 = chain.on_value(z, fold='74')
        keep = np.argsort(-s93)[:TOP_K]
        (zk, s93k, s74k) = (z[keep], s93[keep], s74[keep])
        from metrics import pairwise_hamming as ph, cluster_count, novelty_to_train
        overlap = float('nan') if prev_top is None else float(({tuple(row) for row in zk > 0} & {tuple(row) for row in prev_top > 0}).__len__() / len(zk))
        records.append(dict(round=r, n_unique=int(len(z)), E_mean=float(E.mean()), pool_mean_93=float(s93.mean()), pool_mean_74=float(s74.mean()), topk_mean_93=float(s93k.mean()), topk_min_93=float(s93k.min()), topk_max_93=float(s93k.max()), topk_mean_74=float(s74k.mean()), d93=float(s93k.mean() - om93), d74=float(s74k.mean() - om74), topk_hamming=pairwise_hamming(zk), topk_clusters=int(cluster_count(zk)), topk_novelty=float(novelty_to_train(zk, z0).mean()), overlap_prev=overlap, seconds=time.time() - t0))
        store.update({f'r{r}_z': z, f'r{r}_s93': s93, f'r{r}_s74': s74, f'r{r}_topk_z': zk, f'r{r}_topk_s93': s93k, f'r{r}_topk_s74': s74k, f'r{r}_train': train_z})
        print(f"[round {r}] uniq={len(z)} top93={s93k.mean():.4f} top74={s74k.mean():.4f} H={records[-1]['topk_hamming']:.3f} ({time.time() - t0:.0f}s)")
        train_z = zk.copy()
        prev_top = zk
    np.savez(out_path, records=np.array(records, dtype=object), om93=om93, om74=om74, **store)
    print('saved', out_path)
if __name__ == '__main__':
    main()
