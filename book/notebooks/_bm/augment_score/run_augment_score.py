# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations
import argparse
import json
import os
import sys
import time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
BM_DIR = os.path.dirname(HERE)
Z_PATH = os.path.join(BM_DIR, 'data_input', 'z_128_100.npy')
DEFAULT_GARDN = os.environ.get('GARDN_REPO', '')
if BM_DIR not in sys.path:
    sys.path.insert(0, BM_DIR)
CORE = 'GUCGAGUAGAGUGUGGGCUCAGAUUCGUCUGAGACGGUCGGGUCC'.replace('U', 'T')
PROMOTER = 'GCGCTAATACGACTCACTATAGGG'
AA = 'AA'
NUM_VISIBLE = 128
NUM_HIDDEN = 32
NUM_OUTPUT = 0

def one_hot_encode_str(sequence):
    nucleotides = {'A': 0, 'G': 1, 'C': 2, 'T': 3, 'a': 0, 'g': 1, 'c': 2, 't': 3, 'U': 3, 'u': 3}
    output = np.zeros(shape=(1, 4, len(sequence)))
    idx_lst = [nucleotides[i] for i in sequence]
    rows = np.arange(4)
    mask = rows[:, np.newaxis] == np.array(idx_lst)[np.newaxis, :]
    output[:, mask] = 1
    return output

def contact_map(seq):
    seq_len = seq.shape[1]
    output = np.zeros(shape=(seq_len, seq_len))
    gu_output = np.zeros(shape=(seq_len, seq_len))
    As = np.where(np.argmax(seq, axis=0) == 0)
    Gs = np.where(np.argmax(seq, axis=0) == 1)
    Cs = np.where(np.argmax(seq, axis=0) == 2)
    Ts = np.where(np.argmax(seq, axis=0) == 3)
    output[Gs, :] = 1
    output[:, Cs] += 2
    output[output < 3] = 0
    output[Cs, :] = 1
    output[:, Gs] += 2
    output[output < 3] = 0
    output[As, :] = 1
    output[:, Ts] += 1
    output[output < 2] = 0
    output[Ts, :] = 1
    output[:, As] += 1
    output[output < 2] = 0
    gu_output[Gs, :] = 1
    gu_output[:, Ts] += 1
    gu_output[gu_output < 2] = 0
    gu_output[Ts, :] = 1
    gu_output[:, Gs] += 1
    gu_output[gu_output < 2] = 0
    output += gu_output
    return output

def prototype_ppms_fast(seqs):
    output = np.zeros(shape=(seqs.shape[0], seqs.shape[2], seqs.shape[2]))
    for i in range(seqs.shape[0]):
        output[i, :, :] = contact_map(seqs[i, :, :])
    return output

def _sole_arr(d):
    if len(d) != 1:
        raise ValueError('expected single output, got %s' % list(d))
    return next(iter(d.values()))

class _TF1GraphModel:

    def __init__(self, path: str):
        import tensorflow.compat.v1 as tf1
        self.g = tf1.Graph()
        with self.g.as_default():
            self.sess = tf1.Session(graph=self.g)
            meta = tf1.saved_model.loader.load(self.sess, ['serve'], path)
            sig = meta.signature_def['serving_default']
            self.inputs = {k: self.g.get_tensor_by_name(v.name) for (k, v) in sig.inputs.items()}
            self.outputs = {k: self.g.get_tensor_by_name(v.name) for (k, v) in sig.outputs.items()}

    @staticmethod
    def _sole(d):
        if len(d) != 1:
            raise ValueError('expected single-key dict, got %s' % list(d))
        return next(iter(d.values()))

    def input_by_rank_shape(self, dim1: int):
        for t in self.inputs.values():
            if t.shape.as_list()[1] == dim1:
                return t
        raise KeyError(dim1)

    def run(self, feeds):
        fd = {t: np.asarray(v, dtype=np.float32) for (t, v) in feeds.items()}
        return {k: self.sess.run(t, feed_dict=fd) for (k, t) in self.outputs.items()}

    def close(self):
        self.sess.close()

class ScoreChain:

    def __init__(self, gardn_repo: str, folds=('93', '74'), verbose: bool=True):
        os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
        import tensorflow.compat.v1 as tf1
        tf1.disable_eager_execution()
        self.generator = _TF1GraphModel(os.path.join(gardn_repo, 'models/toehold_generator_2023-04-21'))
        self.predictors = {}
        for f in folds:
            self.predictors[f] = _TF1GraphModel(os.path.join(gardn_repo, 'aptamer/models/big_screen_non_linear_on_off_%s' % f))
        self.gen_in = self.generator._sole(self.generator.inputs)
        self.gen_out = self.generator._sole(self.generator.outputs)
        for p in self.predictors.values():
            p.seq_in = p.input_by_rank_shape(4)
            p.ppm_in = p.input_by_rank_shape(137)
            p.out = p._sole(p.outputs)
        self.promoter_oh = one_hot_encode_str(PROMOTER)[0]
        self.core_oh = one_hot_encode_str(CORE)[0]
        self.aa_oh = one_hot_encode_str(AA)[0]
        if verbose:
            print('[ScoreChain] generator in %s -> out %s' % (tuple(self.gen_in.shape), tuple(self.gen_out.shape)))
            for (f, p) in self.predictors.items():
                print('[ScoreChain] predictor fold %s: seq %s ppm %s -> %s' % (f, tuple(p.seq_in.shape), tuple(p.ppm_in.shape), tuple(p.out.shape)))

    def sequences(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float32).reshape(-1, 128)
        body = _sole_arr(self.generator.run({self.gen_in: z}))
        body = body[:, :, 1:]
        b_region = body[:, :, 12:19]
        body4 = body[:, :, :, 0]
        n = body4.shape[0]
        joined = np.concatenate([np.repeat(self.promoter_oh[None], n, axis=0), body4, np.repeat(self.core_oh[None], n, axis=0), b_region[:, :, :, 0], np.repeat(self.aa_oh[None], n, axis=0)], axis=2)
        assert joined.shape[2] == 137, joined.shape
        return joined

    def on_value(self, z: np.ndarray, fold: str='93', batch_size: int=32) -> np.ndarray:
        z = np.asarray(z, dtype=np.float32).reshape(-1, 128)
        pred = self.predictors[fold]
        out = np.zeros(len(z), dtype=np.float64)
        for s in range(0, len(z), batch_size):
            zb = z[s:s + batch_size]
            seqs = self.sequences(zb)
            ppms = prototype_ppms_fast(seqs)
            res = _sole_arr(pred.run({pred.seq_in: seqs[:, :, :, None], pred.ppm_in: ppms[:, :, :, None]}))
            out[s:s + len(zb)] = res.reshape(-1)
        return out

def build_sampler(kind: str, seed: int=1234, size_limit: int=10):
    import kaiwu as kw
    import kaiwu.common
    if kind == 'sa':
        return (kw.classical.SimulatedAnnealingOptimizer(initial_temperature=100, alpha=0.9, cutoff_temperature=0.01, iterations_per_t=200, size_limit=size_limit, rand_seed=seed), 'kaiwu.classical.SA')
    if kind == 'cim':
        kw.common.CheckpointManager.save_dir = os.path.join(HERE, 'tmp')
        os.makedirs(kw.common.CheckpointManager.save_dir, exist_ok=True)
        sampler = kw.cim.CIMOptimizer(task_name='bm_augment', wait=True)
        sampler = kw.cim.PrecisionReducer(sampler, precision=8, truncated_precision=10, target_bits=550, only_feasible_solution=False)
        return (sampler, 'kaiwu.cim.CIM+PrecisionReducer')
    raise ValueError('unknown sampler kind: %s' % kind)

def train_bm(train_z, max_steps, out_dir, seed, sampler_kind, sampler_seed, num_processes=8, sampler_size_limit=10, verbose=True):
    import torch
    from trainer import Trainer
    from saver import Saver
    from data_loader import CSVDataset
    torch.manual_seed(seed)
    np.random.seed(seed)
    (sampler, tag) = build_sampler(sampler_kind, seed=sampler_seed, size_limit=sampler_size_limit)
    dataset = CSVDataset(np.asarray(train_z, dtype=np.float32))
    loader = torch.utils.data.DataLoader(dataset, batch_size=15, shuffle=True)
    os.makedirs(out_dir, exist_ok=True)
    saver = Saver(log_path=out_dir)
    trainer = Trainer(loader, saver, sampler, num_visible=NUM_VISIBLE, num_hidden=NUM_HIDDEN, num_output=NUM_OUTPUT)
    trainer.set_learning_parameters(0.02, 0.01, 0.0)
    trainer.set_cost_parameter(alpha=0.5, beta=10)
    t0 = time.time()
    trainer.train(max_steps=max_steps, save_path=out_dir, num_processes=num_processes)
    if verbose:
        print('    [Trainer] %d steps in %.1fs, backend=%s' % (max_steps, time.time() - t0, tag))
    return (trainer.bm_net, sampler, tag)

def generate_z(bm_net, sampler_kind, n_target, seed, gen_size_limit=50, max_tries=600, verbose=True):
    (sampler, _) = build_sampler(sampler_kind, seed=seed, size_limit=gen_size_limit)
    (outs, tries, total) = ([], 0, 0)
    while total < n_target and tries < max_tries:
        sol = bm_net.sample(sampler).detach().cpu().numpy()[:, :NUM_VISIBLE]
        outs.append(sol)
        tries += 1
        total = len(np.unique(np.vstack(outs), axis=0))
    arr = np.unique(np.vstack(outs), axis=0)
    if verbose:
        print('    [generate] %d sample() calls -> %d unique (target %d%s)' % (tries, len(arr), n_target, ', capped by max_tries' if total < n_target else ''))
    return (arr, tries)

def pairwise_hamming(z: np.ndarray) -> np.ndarray:
    z = (np.asarray(z) > 0).astype(np.int8)
    n = len(z)
    d = (z[:, None, :] != z[None, :, :]).mean(axis=-1)
    iu = np.triu_indices(n, k=1)
    return d[iu]

def novelty_to_train(z: np.ndarray, train_z: np.ndarray) -> np.ndarray:
    z = (np.asarray(z) > 0).astype(np.int8)
    t = (np.asarray(train_z) > 0).astype(np.int8)
    d = (z[:, None, :] != t[None, :, :]).mean(axis=-1)
    return d.min(axis=1)

def diversity_report(z, train_z):
    h = pairwise_hamming(z)
    nov = novelty_to_train(z, train_z)
    return {'n': int(len(z)), 'pairwise_hamming_mean': float(h.mean()) if len(h) else float('nan'), 'novelty_min_hamming_mean': float(nov.mean()), 'novelty_min_hamming_min': float(nov.min()), 'exact_copies_of_train': int((nov == 0).sum())}

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--gardn-repo', default=DEFAULT_GARDN)
    ap.add_argument('--rounds', type=int, default=3, help='number of BM augmentation rounds')
    ap.add_argument('--max-steps', type=int, default=101, help='BM training steps per round (train_bm notebook uses 101)')
    ap.add_argument('--n-gen', type=int, default=400, help='candidate samples per round after deduplication')
    ap.add_argument('--top-k', type=int, default=100, help='number of top-scoring candidates kept per round')
    ap.add_argument('--folds', default='93,74', help='discriminator folds, comma separated; first fold is primary')
    ap.add_argument('--sampler', default='sa', choices=['sa', 'cim'], help='sampling backend: sa = Kaiwu simulated annealing (default), cim = Kaiwu CIM')
    ap.add_argument('--num-processes', type=int, default=8, help='Trainer positive-phase multiprocessing workers (train_bm notebook uses 10)')
    ap.add_argument('--sampler-size-limit', type=int, default=10, help='samples per solver call during training (notebook uses 10)')
    ap.add_argument('--gen-size-limit', type=int, default=50, help='samples per solver call during generation; affects efficiency only')
    ap.add_argument('--seed', type=int, default=10)
    ap.add_argument('--out', default=os.path.join(HERE, 'results'))
    args = ap.parse_args()
    folds = tuple(args.folds.split(','))
    main_fold = folds[0]
    os.makedirs(args.out, exist_ok=True)
    np.random.seed(args.seed)
    z_bin = np.load(Z_PATH).astype(np.float64)
    print('[data] z_128_100.npy:', z_bin.shape, 'mean=%.4f' % z_bin.mean())
    provenance = {}
    vec_path = os.path.join(args.gardn_repo, 'aptamer/stat_tests/final_vecs_93_4_25.npy')
    z_cont = None
    if os.path.exists(vec_path):
        vecs = np.load(vec_path)
        z_cont = vecs[0, :, :, 1]
        match = float(((z_cont > 0).astype(np.int64) == z_bin.astype(np.int64)).mean())
        provenance = {'source': 'aptamer/stat_tests/final_vecs_93_4_25.npy', 'shape': list(vecs.shape), 'rule': 'z_binary = (vecs[0,:,:,1] > 0)', 'element_match_ratio': match}
        print('[provenance] binarization match rate = %.6f' % match)
    else:
        print('[provenance] %s not found; skip gradient reference' % vec_path)
    print('[score] load GARDN scoring chain (folds=%s) ...' % ','.join(folds))
    chain = ScoreChain(args.gardn_repo, folds=folds)
    metrics = {'provenance': provenance, 'folds': list(folds), 'main_fold': main_fold, 'bm_impl': 'bm_generation/trainer.py Trainer + kaiwu.torch_plugin.BoltzmannMachine', 'sampler_kind': args.sampler, 'args': vars(args), 'rounds': []}
    t0 = time.time()
    origin_scores = chain.on_value(z_bin, fold=main_fold)
    print('[round 0] origin (train z)      mean=%.4f std=%.4f  (%.0fs)' % (origin_scores.mean(), origin_scores.std(), time.time() - t0))
    metrics['origin'] = {'mean': float(origin_scores.mean()), 'std': float(origin_scores.std()), 'min': float(origin_scores.min()), 'max': float(origin_scores.max()), 'diversity': diversity_report(z_bin, z_bin)}
    grad_scores = None
    if z_cont is not None:
        grad_scores = chain.on_value(z_cont, fold=main_fold)
        print('[round 0] grad (continuous z) mean=%.4f std=%.4f' % (grad_scores.mean(), grad_scores.std()))
        metrics['grad'] = {'mean': float(grad_scores.mean()), 'std': float(grad_scores.std()), 'min': float(grad_scores.min()), 'max': float(grad_scores.max())}
    rng = np.random.RandomState(args.seed + 999)
    rand_z = rng.randint(0, 2, size=z_bin.shape).astype(np.float64)
    rand_scores = chain.on_value(rand_z, fold=main_fold)
    print('[round 0] random binary z        mean=%.4f std=%.4f' % (rand_scores.mean(), rand_scores.std()))
    metrics['random'] = {'mean': float(rand_scores.mean()), 'std': float(rand_scores.std()), 'diversity': diversity_report(rand_z, z_bin)}
    saved = {'origin_z': z_bin, 'origin_scores': origin_scores, 'random_z': rand_z, 'random_scores': rand_scores}
    if grad_scores is not None:
        saved['grad_z'] = z_cont
        saved['grad_scores'] = grad_scores
    if len(folds) > 1:
        for (name, zz) in [('origin', z_bin), ('random', rand_z), ('grad', z_cont)]:
            if zz is None:
                continue
            cross = chain.on_value(zz, fold=folds[1])
            metrics[name]['cross_fold_%s_mean' % folds[1]] = float(cross.mean())
    train_z = z_bin.copy()
    for r in range(1, args.rounds + 1):
        t0 = time.time()
        print('[round %d] train BM with bm_generation/Trainer (max_steps=%d) ...' % (r, args.max_steps))
        round_dir = os.path.join(args.out, 'bm_round%d' % r)
        (bm_net, _, tag) = train_bm(train_z, args.max_steps, round_dir, seed=args.seed + r, sampler_kind=args.sampler, sampler_seed=args.seed + 100 * r, num_processes=args.num_processes, sampler_size_limit=args.sampler_size_limit)
        (gen, tries) = generate_z(bm_net, args.sampler, n_target=args.n_gen, seed=args.seed + 7 + r, gen_size_limit=args.gen_size_limit)
        gen_scores = chain.on_value(gen, fold=main_fold)
        order = np.argsort(-gen_scores)
        keep = order[:args.top_k]
        rec = {'round': r, 'backend': tag, 'n_generated': int(len(gen)), 'sample_calls': int(tries), 'bm_mean': float(gen_scores.mean()), 'bm_std': float(gen_scores.std()), 'bm_median': float(np.median(gen_scores)), 'bm_max': float(gen_scores.max()), 'topk_mean': float(gen_scores[keep].mean()), 'frac_above_origin_mean': float((gen_scores > origin_scores.mean()).mean()), 'seconds': round(time.time() - t0, 1), 'diversity': diversity_report(gen, z_bin)}
        if len(folds) > 1:
            cross = chain.on_value(gen, fold=folds[1])
            rec['cross_fold_%s_mean' % folds[1]] = float(cross.mean())
        metrics['rounds'].append(rec)
        saved['round%d_z' % r] = gen
        saved['round%d_scores' % r] = gen_scores
        saved['round%d_keep_idx' % r] = keep
        print('[round %d] generated %d unique samples  score mean=%.4f (origin %.4f)  top%d mean=%.4f  (%.0fs)' % (r, len(gen), gen_scores.mean(), origin_scores.mean(), args.top_k, gen_scores[keep].mean(), rec['seconds']))
        train_z = gen[keep][:, :NUM_VISIBLE].copy()
    final_scores = saved['round%d_scores' % args.rounds]
    plot_scores(saved, origin_scores, grad_scores, final_scores, rand_scores, args.out)
    plot_rounds(metrics, origin_scores, args.out)
    plot_advantage(saved, z_bin, args.out)
    with open(os.path.join(args.out, 'metrics.json'), 'w', encoding='utf8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    np.savez_compressed(os.path.join(args.out, 'rounds.npz'), **saved)
    print('[done] results written to %s' % args.out)

def plot_scores(saved, origin_scores, grad_scores, final_scores, random_scores, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    (fig, ax) = plt.subplots(figsize=(10, 6.2))
    sns.kdeplot(final_scores, color='tab:blue', lw=2.5, label='bm_score', ax=ax)
    ax.hist(final_scores, bins=30, color='tab:blue', alpha=0.25, density=True)
    if grad_scores is not None:
        sns.kdeplot(grad_scores, color='tab:red', lw=2.5, label='grad_score', ax=ax)
        ax.hist(grad_scores, bins=30, color='tab:red', alpha=0.2, density=True)
    if random_scores is not None:
        sns.kdeplot(random_scores, color='gray', lw=1.8, ls='--', label='random z (control)', ax=ax)
    sns.kdeplot(origin_scores, color='tab:orange', lw=2.5, label='origin_score', ax=ax)
    ax.hist(origin_scores, bins=30, color='tab:orange', alpha=0.2, density=True)
    ax.set_xlabel('Scores')
    ax.set_ylabel('Density')
    ax.legend()
    fig.tight_layout()
    path = os.path.join(out_dir, 'bm_augmentation_scores.png')
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print('[plot] %s' % path)

def plot_rounds(metrics, origin_scores, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rounds = metrics['rounds']
    xs = [0] + [r['round'] for r in rounds]
    bm_mean = [origin_scores.mean()] + [r['bm_mean'] for r in rounds]
    bm_std = [origin_scores.std()] + [r['bm_std'] for r in rounds]
    topk = [origin_scores.mean()] + [r['topk_mean'] for r in rounds]
    grad = metrics.get('grad', {}).get('mean')
    rand = metrics.get('random', {}).get('mean')
    (fig, ax) = plt.subplots(figsize=(7.5, 5))
    ax.errorbar(xs, bm_mean, yerr=bm_std, marker='o', capsize=4, label='BM samples (mean±std)', color='tab:blue')
    ax.plot(xs, topk, marker='s', label='BM top-k (next-round training set)', color='tab:green')
    ax.axhline(origin_scores.mean(), ls='--', color='tab:orange', label='origin (train z) mean')
    if grad is not None:
        ax.axhline(grad, ls=':', color='tab:red', label='grad (continuous z) mean')
    if rand is not None:
        ax.axhline(rand, ls='-.', color='gray', label='random z (control) mean')
    ax.set_xlabel('augmentation round')
    ax.set_ylabel('predicted ON value (score)')
    ax.set_title('BM data augmentation: score per round')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, 'bm_augmentation_rounds.png')
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print('[plot] %s' % path)

def plot_advantage(saved, train_z, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    (fig, ax) = plt.subplots(figsize=(7.5, 5))
    groups = []
    if saved.get('random_scores') is not None:
        groups.append(('random z (control)', saved['random_z'], saved['random_scores'], 'gray', '^', 0.5))
    r = max((k for k in saved if k.startswith('round') and k.endswith('_scores')))
    rz = saved[r.replace('_scores', '_z')]
    groups.append(('BM samples (final round)', rz, saved[r], 'tab:blue', 'o', 0.6))
    groups.append(('origin (train z)', saved['origin_z'], saved['origin_scores'], 'tab:orange', 's', 0.9))
    for (label, z, sc, c, m, a) in groups:
        nov = novelty_to_train(z, train_z)
        ax.scatter(nov, sc, c=c, marker=m, alpha=a, s=28, label=label)
    ax.set_xlabel('novelty: min Hamming distance to training z')
    ax.set_ylabel('predicted ON value (score)')
    ax.set_title('BM data augmentation: high-score AND novel candidates')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, 'bm_augmentation_advantage.png')
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print('[plot] %s' % path)

def _silence_trainer_plots():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.show = lambda *a, **k: plt.close('all')
if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    _silence_trainer_plots()
    import kaiwu as kw
    import kaiwu.common
    kw.common.set_log_level('ERROR')
    import torch
    import torch.multiprocessing as mp
    torch.cuda.is_available = lambda : False
    mp.set_start_method('spawn', force=True)
    main()
