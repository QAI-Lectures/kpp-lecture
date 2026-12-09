# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import torch

def visible(x, num_visible=128):
    x = np.asarray(x)
    v = x[:, :num_visible]
    if v.min() >= 0 and v.max() <= 1:
        v = v * 2 - 1
    return v.astype(np.int8)

def pairwise_hamming(z):
    z = np.asarray(z, dtype=np.float32)
    n = len(z)
    if n < 2:
        return 0.0
    gram = z @ z.T
    dist = (z.shape[1] - gram) / 2.0
    iu = np.triu_indices(n, k=1)
    return float(dist[iu].mean() / z.shape[1])

def hamming_matrix(z):
    z = np.asarray(z, dtype=np.float32)
    gram = z @ z.T
    dist = (z.shape[1] - gram) / 2.0
    return dist / z.shape[1]

def unique_ratio(x):
    x = np.asarray(x)
    return len(np.unique(x, axis=0)) / max(1, len(x))

def cluster_count(z, thr=0.15):
    d = hamming_matrix(z)
    n = len(z)
    assigned = np.full(n, -1)
    cid = 0
    for i in range(n):
        if assigned[i] != -1:
            continue
        members = np.where((d[i] <= thr) & (assigned == -1))[0]
        assigned[members] = cid
        cid += 1
    return cid

def cluster_sizes(z, thr=0.15):
    d = hamming_matrix(z)
    n = len(z)
    assigned = np.full(n, -1)
    (cid, sizes) = (0, [])
    for i in range(n):
        if assigned[i] != -1:
            continue
        members = np.where((d[i] <= thr) & (assigned == -1))[0]
        assigned[members] = cid
        sizes.append(len(members))
        cid += 1
    return np.array(sizes)

def novelty_to_train(z, train, num_visible=128):
    z = np.asarray(visible(z, num_visible), dtype=np.float32)
    t = np.asarray(train, dtype=np.float32)
    if t.min() >= 0 and t.max() <= 1:
        t = t * 2 - 1
    d = (z.shape[1] - z @ t.T) / 2.0 / z.shape[1]
    return d.min(axis=1)

def exact_copies(z, train, num_visible=128):
    z = visible(z, num_visible)
    t = np.asarray(train)
    if t.min() >= 0 and t.max() <= 1:
        t = t * 2 - 1
    t = t.astype(np.int8)
    return int(sum((any((np.array_equal(row, tr) for tr in t)) for row in z)))

def hamiltonian(model, x):
    x = np.asarray(x)
    n_nodes = getattr(model, 'num_nodes', None)
    if n_nodes is None:
        n_nodes = getattr(model, 'num_visible', 128) + getattr(model, 'num_hidden', 32)
    if x.shape[1] > n_nodes:
        x = x[:, :n_nodes]
    with torch.no_grad():
        t = torch.FloatTensor(np.asarray(x, dtype=np.float32))
        return model(t).detach().cpu().numpy()

def summarize(x, model, train, num_visible=128, cluster_thr=0.15):
    z = visible(x, num_visible)
    nov = novelty_to_train(x, train, num_visible)
    h = hamiltonian(model, x)
    return {'n': len(x), 'unique_rows': int(len(np.unique(np.asarray(x), axis=0))), 'unique_z': int(len(np.unique(z, axis=0))), 'unique_ratio': unique_ratio(x), 'hamming_mean': pairwise_hamming(z), 'clusters': cluster_count(z, cluster_thr), 'largest_cluster': int(cluster_sizes(z, cluster_thr).max()) if len(z) else 0, 'novelty_mean': float(nov.mean()), 'novelty_min': float(nov.min()), 'copies': exact_copies(x, train, num_visible), 'energy_mean': float(h.mean()), 'energy_std': float(h.std()), 'energy_min': float(h.min())}
