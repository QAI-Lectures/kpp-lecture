# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import argparse
import json
import os
import sys
import time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from optimizers import build_arms, FASTSA_AVAILABLE
from metrics import visible, summarize, cluster_count
DEFAULT_GARDN = os.environ.get('GARDN_REPO', '')
DEFAULT_AUG = os.environ.get('AUGMENT_SCORE_DIR', os.path.join(os.path.dirname(os.path.dirname(__file__)), 'augment_score'))

def load_or_train_model(model_path, data_path, force_train=False):
    import torch
    import kaiwu as kw
    import kaiwu.common
    from kaiwu.torch_plugin import BoltzmannMachine
    if os.path.exists(model_path) and (not force_train):
        print(f'[model] reuse existing weights {model_path}')
        return torch.load(model_path, weights_only=False)
    print('[model] no weights found; train 101 steps with the official Trainer ...')
    from trainer import Trainer
    from saver import Saver
    from data_loader import CSVDataset
    kw.common.set_log_level('ERROR')
    torch.cuda.is_available = lambda : False
    data = np.load(data_path).T
    sampler = kw.classical.SimulatedAnnealingOptimizer(initial_temperature=100, alpha=0.9, cutoff_temperature=0.01, iterations_per_t=200, size_limit=10, rand_seed=1234)
    dataloader = torch.utils.data.DataLoader(CSVDataset(data), batch_size=15, shuffle=True)
    trainer = Trainer(dataloader, Saver(), sampler, num_visible=128, num_hidden=32, num_output=0)
    trainer.set_learning_parameters(0.02, 0.01, 0.0)
    trainer.set_cost_parameter(alpha=0.5, beta=10)
    trainer.train(max_steps=101, save_path=os.path.dirname(model_path) or '.', num_processes=10)
    model = BoltzmannMachine(160)
    model.load_state_dict(torch.load(model_path, weights_only=False).state_dict())
    return model

def load_scorer(aug_dir, gardn_repo, folds=('93', '74')):
    import importlib.util
    path = os.path.join(aug_dir, 'run_augment_score.py')
    if not (os.path.exists(path) and os.path.isdir(gardn_repo)):
        return None
    spec = importlib.util.spec_from_file_location('augment_score_ras', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['augment_score_ras'] = mod
    spec.loader.exec_module(mod)
    return mod.ScoreChain(gardn_repo, folds=folds, verbose=False)

def run_cutoff_sweep(model, train_z, k, cutoffs, seed=7):
    from optimizers import FastSAOptimizer
    rows = []
    for c in cutoffs:
        opt = FastSAOptimizer(size_limit=k, rand_seed=seed, thread_num=0, matrix_mode='auto', initial_temperature=100.0, alpha=0.9, cutoff_temperature=c, iterations_per_t=200)
        t0 = time.perf_counter()
        s = opt.solve(model.get_ising_matrix())
        dt = time.perf_counter() - t0
        x = ((s[:, :-1] + 1) / 2).astype(np.float32)
        m = summarize(x, model, train_z, 128)
        m.update(cutoff=c, elapsed=dt, unique_frac=m['unique_z'] / k)
        rows.append(m)
        print(f"  Tcut={c:6.3f}  {dt:5.2f}s  uniq {m['unique_z']:3d}/{k}  H {m['hamming_mean']:.3f}  cl {m['clusters']:3d}  E {m['energy_mean']:8.3f}")
    return rows

def run_grid_scan(model, train_z, k, sweeps_list, cutoffs, seed=7):
    from optimizers import FastSAOptimizer
    rows = []
    for s in sweeps_list:
        for c in cutoffs:
            opt = FastSAOptimizer(size_limit=k, rand_seed=seed, thread_num=0, matrix_mode='auto', initial_temperature=100.0, alpha=0.9, cutoff_temperature=c, iterations_per_t=s)
            t0 = time.perf_counter()
            x_spin = opt.solve(model.get_ising_matrix())
            dt = time.perf_counter() - t0
            x = ((x_spin[:, :-1] + 1) / 2).astype(np.float32)
            m = summarize(x, model, train_z, 128)
            m.update(sweeps=s, cutoff=c, elapsed=dt, unique_frac=m['unique_z'] / k)
            rows.append(m)
            print(f"  sweeps={s:3d} Tcut={c:6.3f}  {dt:6.3f}s  uniq {m['unique_z']:3d}  H {m['hamming_mean']:.3f}  E {m['energy_mean']:8.3f}")
    return rows

def run(args):
    import torch
    import kaiwu as kw
    import kaiwu.common
    kw.common.set_log_level('ERROR')
    os.makedirs(os.path.join(ROOT, 'test'), exist_ok=True)
    model = load_or_train_model(args.model, os.path.join(ROOT, 'data_input/z_128_100.npy'), force_train=args.retrain)
    model.eval()
    train_z = np.load(os.path.join(ROOT, 'data_input/z_128_100.npy')).astype(np.int8)
    print(f'[data] train z: {train_z.shape}')
    arms = build_arms(size_limit=args.k, seed=args.seed, initial_temperature=100.0, alpha=0.9, cutoff_temperature=0.01, cutoff_warm=args.cutoff_warm, cutoff_fast=args.cutoff_fast, sweeps_fast=args.sweeps_fast, iterations_per_t=200, thread_num=args.threads, matrix_mode=args.matrix_mode, max_iter=args.tabu_iter, gibbs_steps=args.gibbs_steps)
    results = {}
    for arm in arms:
        t0 = time.perf_counter()
        draws = []
        try:
            for rep in range(args.repeats):
                draws.append(arm.draw(model, call_idx=rep))
        except Exception as exc:
            print(f'[skip] {arm.name}: {type(exc).__name__}: {exc}')
            continue
        elapsed = time.perf_counter() - t0
        X = np.vstack(draws)
        pool = np.unique(X, axis=0)
        results[arm.name] = dict(X=X, pool=pool, draws=draws, elapsed=elapsed, per_call=elapsed / max(1, len(draws)))
        print(f'[{arm.name:9s}] {X.shape[0]:4d} samples -> pool {len(pool):4d}  {elapsed:6.2f}s  ({elapsed / len(draws) * 1000:6.0f} ms/call)')
    rows = []
    for (name, r) in results.items():
        z = visible(r['pool'], 128)
        s = summarize(r['pool'], model, train_z, 128)
        s.update(name=name, elapsed=r['elapsed'], per_call=r['per_call'], pool_size=len(r['pool']), calls=len(r['draws']))
        rows.append(s)
    sweep_rows = []
    if not args.no_sweep:
        print('\n[cutoff sweep] FastSA cutoff vs diversity/energy')
        cutoffs = [float(v) for v in args.cutoffs.split(',')]
        sweep_rows = run_cutoff_sweep(model, train_z, args.sweep_k, cutoffs, args.seed)
    grid_rows = []
    if not args.no_grid:
        print('\n[grid scan] sweeps_per_beta × Tcut')
        grid_rows = run_grid_scan(model, train_z, args.sweep_k, [int(v) for v in args.sweeps.split(',')], [float(v) for v in args.grid_cutoffs.split(',')], args.seed)
    scorer = None if args.no_gardn else load_scorer(DEFAULT_AUG, DEFAULT_GARDN)
    if scorer is not None:
        print('[gardn] scoring ...')
        for s in rows:
            pool = results[s['name']]['pool']
            z = visible(pool, 128)
            z01 = (z + 1) / 2
            for fold in ('93', '74'):
                t = time.perf_counter()
                sc = scorer.on_value(z01, fold=fold)
                results[s['name']][f'score{fold}'] = sc
                s[f'score{fold}_mean'] = float(sc.mean())
                s[f'score{fold}_std'] = float(sc.std())
                s[f'score{fold}_max'] = float(sc.max())
                print(f"    {s['name']:9s} fold{fold}: mean {sc.mean():.4f} (sd {sc.std():.4f}, max {sc.max():.4f})  {time.perf_counter() - t:.1f}s")
            sc93 = results[s['name']]['score93']
            top = np.argsort(-sc93)[:min(args.topk, len(sc93))]
            s['topk'] = len(top)
            s['top93_mean'] = float(sc93[top].mean())
            if 'score74' in results[s['name']]:
                sc74 = results[s['name']]['score74']
                s['top74_mean'] = float(sc74[top].mean())
                s['top74_std'] = float(sc74[top].std())
            print(f"    {s['name']:9s} top{len(top)}: fold93 {s['top93_mean']:.4f}" + (f" | fold74 {s['top74_mean']:.4f}" if 'top74_mean' in s else ''))
    out = {f'{n}_pool': r['pool'] for (n, r) in results.items()}
    for (n, r) in results.items():
        out[f'{n}_draws'] = np.array(r['draws'], dtype=object)
        for fold in ('93', '74'):
            if f'score{fold}' in r:
                out[f'{n}_score{fold}'] = r[f'score{fold}']
    out['train_z'] = train_z
    out['metrics_json'] = np.array(json.dumps(rows))
    out['sweep_json'] = np.array(json.dumps(sweep_rows))
    out['grid_json'] = np.array(json.dumps(grid_rows))
    out['config_json'] = np.array(json.dumps(vars(args)))
    np.savez_compressed(os.path.join(ROOT, 'test/opt_bench.npz'), **out)
    keys = ['name', 'n', 'unique_ratio', 'hamming_mean', 'clusters', 'novelty_mean', 'energy_mean', 'energy_std', 'score93_mean', 'score74_mean', 'top93_mean', 'top74_mean', 'elapsed']
    keys = [k for k in keys if k in rows[0]]
    width = {k: max(len(k), *(len(_fmt(r.get(k))) for r in rows)) for k in keys}
    print('\n' + '  '.join((k.ljust(width[k]) for k in keys)))
    print('  '.join(('-' * width[k] for k in keys)))
    for r in rows:
        print('  '.join((_fmt(r.get(k)).ljust(width[k]) for k in keys)))
    return rows

def _fmt(v):
    if isinstance(v, float):
        return f'{v:.4f}'
    return str(v)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--k', type=int, default=100, help='samples per call / independent chains')
    p.add_argument('--repeats', type=int, default=5, help='repeat rounds')
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--threads', type=int, default=0, help='FastSA threads, 0 = auto')
    p.add_argument('--matrix-mode', default='auto', choices=['auto', 'dense', 'sparse'])
    p.add_argument('--tabu-iter', type=int, default=200)
    p.add_argument('--gibbs-steps', type=int, default=100)
    p.add_argument('--topk', type=int, default=100)
    p.add_argument('--cutoff-warm', type=float, default=0.5)
    p.add_argument('--cutoff-fast', type=float, default=0.05)
    p.add_argument('--sweeps-fast', type=int, default=2)
    p.add_argument('--cutoffs', default='0.01,0.1,0.2,0.3,0.5,1.0,2.0,5.0')
    p.add_argument('--sweep-k', type=int, default=100)
    p.add_argument('--no-sweep', action='store_true')
    p.add_argument('--sweeps', default='1,2,4,8,16,64,200')
    p.add_argument('--grid-cutoffs', default='0.02,0.05,0.1,0.2,0.5,1.0')
    p.add_argument('--no-grid', action='store_true')
    p.add_argument('--model', default=os.path.join(ROOT, 'test/rbm_model100.pth'))
    p.add_argument('--retrain', action='store_true')
    p.add_argument('--no-gardn', action='store_true')
    args = p.parse_args()
    rows = run(args)
    return rows
if __name__ == '__main__':
    import torch
    import torch.multiprocessing as mp
    mp.set_start_method('spawn', force=True)
    torch.cuda.is_available = lambda : False
    main()
