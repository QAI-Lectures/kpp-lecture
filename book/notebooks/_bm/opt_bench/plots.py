# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from metrics import hamming_matrix, visible
matplotlib.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Hiragino Sans GB', 'STHeiti', 'Songti SC', 'Heiti TC']
matplotlib.rcParams['axes.unicode_minus'] = False
ARM_ORDER = ['sa_fixed', 'sa_fresh', 'fastsa_cold', 'fastsa_warm', 'fastsa_fast', 'tabu', 'gibbs']
ARM_COLOR = {'sa_fixed': '#d62728', 'sa_fresh': '#ff7f0e', 'fastsa_cold': '#1f77b4', 'fastsa_warm': '#2ca02c', 'fastsa_fast': '#17becf', 'tabu': '#9467bd', 'gibbs': '#7f7f7f'}
ARM_CN = {'sa_fixed': 'SA fixed seed', 'sa_fresh': 'SA fresh seed', 'fastsa_cold': 'FastSA Tcut=0.01', 'fastsa_warm': 'FastSA Tcut=0.5', 'fastsa_fast': 'FastSA sweeps=2 Tcut=0.05', 'tabu': 'Tabu search', 'gibbs': 'Gibbs 100 steps'}
ARM_LABEL_OFFSET = {'sa_fixed': (7, 5), 'sa_fresh': (-9, -4), 'fastsa_cold': (7, -13), 'fastsa_fast': (9, 4), 'fastsa_warm': (-9, -12), 'tabu': (-9, 8), 'gibbs': (-9, 0)}

def plot_cutoff_sweep(sweep, gibbs_energy=None, ax=None):
    if ax is None:
        (fig, ax) = plt.subplots(1, 2, figsize=(11, 3.8))
    c = [r['cutoff'] for r in sweep]
    ax[0].plot(c, [r['unique_frac'] for r in sweep], 'o-', color='#1f77b4', label='unique / k')
    ax[0].plot(c, [r['hamming_mean'] for r in sweep], 's--', color='#2ca02c', label='pairwise Hamming')
    ax[0].axhline(1.0, color='k', lw=0.6, ls=':')
    ax[0].axhline(0.5, color='k', lw=0.6, ls=':')
    ax[0].set_xscale('log')
    ax[0].set_xlabel('FastSA cutoff $T_{cut}$')
    ax[0].set_ylabel('fraction')
    ax[0].set_ylim(-0.03, 1.08)
    ax[0].legend(fontsize=8)
    ax[0].set_title('Diversity: only a higher Tcut avoids duplicates', fontsize=10)
    ax[1].plot(c, [r['energy_mean'] for r in sweep], 'o-', color='#d62728')
    ax[1].fill_between(c, [r['energy_mean'] - r['energy_std'] for r in sweep], [r['energy_mean'] + r['energy_std'] for r in sweep], color='#d62728', alpha=0.15)
    if gibbs_energy is not None:
        ax[1].axhline(gibbs_energy, color='#7f7f7f', ls='--', lw=1.2, label=f'Gibbs(100 steps) energy {gibbs_energy:.2f}')
        ax[1].legend(fontsize=8)
    ax[1].set_xscale('log')
    ax[1].set_xlabel('FastSA cutoff $T_{cut}$')
    ax[1].set_ylabel('model energy H (lower is better)')
    ax[1].set_title('Quality: lower temperature helps until duplicates appear', fontsize=10)
    for a in ax:
        a.grid(alpha=0.25)
    return ax

def plot_quality_diversity(df, xcol='hamming_mean', ycol='energy_mean', size_col='pool_size', ax=None, annotate=True):
    if ax is None:
        (fig, ax) = plt.subplots(figsize=(6.2, 4.6))
    ax.margins(x=0.12, y=0.12)
    for (_, r) in df.iterrows():
        name = r['name']
        ax.scatter(r[xcol], r[ycol], s=120, color=ARM_COLOR.get(name, 'k'), edgecolor='k', linewidth=0.6, zorder=3)
        if annotate:
            (dx, dy) = ARM_LABEL_OFFSET.get(name, (6, 5))
            ax.annotate(ARM_CN.get(name, name), (r[xcol], r[ycol]), textcoords='offset points', xytext=(dx, dy), fontsize=8, ha='right' if dx < 0 else 'left')
    ax.axvline(0.5, color='k', ls=':', lw=0.8)
    ax.text(0.505, ax.get_ylim()[1], 'random independent samples', fontsize=7, va='top')
    ax.set_xlabel('Diversity: pairwise Hamming (smaller means more homogeneous)')
    ax.set_ylabel('Quality: model energy H (lower is better)')
    ax.set_title('Quality-diversity plane', fontsize=10)
    ax.grid(alpha=0.25)
    return ax

def plot_energy_dist(x_arrays, model, ax=None, bins=40):
    from metrics import hamiltonian
    if ax is None:
        (fig, ax) = plt.subplots(figsize=(6.4, 3.8))
    for (name, X) in x_arrays.items():
        H = hamiltonian(model, X)
        ax.hist(H, bins=bins, density=True, histtype='step', lw=1.4, color=ARM_COLOR.get(name, 'k'), label=ARM_CN.get(name, name))
    ax.set_xlabel('model energy H')
    ax.set_ylabel('density')
    ax.legend(fontsize=7)
    ax.set_title('Energy: optimizer convergence vs sampler spread', fontsize=10)
    ax.grid(alpha=0.2)
    return ax

def plot_hamming_heatmaps(pools, arm_order=None, max_n=150, cmap='magma'):
    arm_order = arm_order or [a for a in ARM_ORDER if a in pools]
    n = len(arm_order)
    (fig, axes) = plt.subplots(1, n, figsize=(2.5 * n, 2.9))
    if n == 1:
        axes = [axes]
    for (ax, name) in zip(axes, arm_order):
        z = visible(pools[name], 128)[:max_n]
        d = hamming_matrix(z)
        order = np.argsort(d.sum(axis=1))
        im = ax.imshow(d[np.ix_(order, order)], cmap=cmap, vmin=0, vmax=0.5)
        ax.set_title(f'{ARM_CN.get(name, name)}\nH={d[np.triu_indices(len(z), 1)].mean():.3f}', fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.75, label='normalized Hamming distance')
    return fig

def plot_grid(grid, ax=None):
    import pandas as pd
    d = pd.DataFrame(grid)
    sweeps = sorted(d['sweeps'].unique())
    cutoffs = sorted(d['cutoff'].unique())
    U = d.pivot(index='sweeps', columns='cutoff', values='unique_frac').loc[sweeps, cutoffs]
    E = d.pivot(index='sweeps', columns='cutoff', values='energy_mean').loc[sweeps, cutoffs]
    if ax is None:
        (fig, ax) = plt.subplots(1, 2, figsize=(11.5, 3.8))
    for (a, M, ttl, cmap, lim) in ((ax[0], U.values, 'unique rate unique/k (1 = full supply)', 'viridis', (0, 1)), (ax[1], E.values, 'mean energy H (lower is better)', 'RdYlGn_r', None)):
        im = a.imshow(M, aspect='auto', cmap=cmap, vmin=lim[0] if lim else None, vmax=lim[1] if lim else None, origin='lower')
        a.set_xticks(range(len(cutoffs)))
        a.set_xticklabels([f'{c:g}' for c in cutoffs], fontsize=8)
        a.set_yticks(range(len(sweeps)))
        a.set_yticklabels([str(s) for s in sweeps], fontsize=8)
        a.set_xlabel('Tcut')
        a.set_ylabel('sweeps / beta')
        a.set_title(ttl, fontsize=9)
        for i in range(len(sweeps)):
            for j in range(len(cutoffs)):
                v = M[i, j]
                a.text(j, i, f'{v:.2f}' if abs(v) < 10 else f'{v:.0f}', ha='center', va='center', fontsize=6.5, color='w' if v < M.mean() else 'k')
        a.figure.colorbar(im, ax=a, shrink=0.85)
    return ax

def plot_pca(pools, train, arm_order=None, n_per=120):
    arm_order = arm_order or [a for a in ARM_ORDER if a in pools]
    tr = np.asarray(train, dtype=np.float32)
    tr = (tr + 1) / 2 if tr.min() < 0 else tr
    sub = {n: ((visible(pools[n], 128)[:n_per] + 1) / 2).astype(np.float32) for n in arm_order}
    X = np.vstack([tr] + [sub[n] for n in arm_order])
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-08)
    p = PCA(n_components=2, random_state=0).fit(Xs)
    P = p.transform(Xs)
    off = len(tr)
    ncol = 3
    nrow = int(np.ceil(len(arm_order) / ncol))
    (fig, axes) = plt.subplots(nrow, ncol, figsize=(4.1 * ncol, 3.5 * nrow), squeeze=False)
    for (i, name) in enumerate(arm_order):
        ax = axes[i // ncol][i % ncol]
        k = len(sub[name])
        ax.scatter(P[off:off + k, 0], P[off:off + k, 1], s=12, color=ARM_COLOR.get(name, 'k'), alpha=0.75, label='generated')
        ax.scatter(P[:len(tr), 0], P[:len(tr), 1], s=14, marker='x', color='#444444', alpha=0.6, label='training z')
        ax.set_title(ARM_CN.get(name, name), fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        if i == 0:
            ax.legend(fontsize=7)
        off += k
    for j in range(len(arm_order), nrow * ncol):
        axes[j // ncol][j % ncol].axis('off')
    fig.suptitle(f'PCA（PC1 {p.explained_variance_ratio_[0]:.1%} / PC2 {p.explained_variance_ratio_[1]:.1%}）', fontsize=10)
    fig.tight_layout()
    return fig
