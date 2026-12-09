# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOSS_RE = re.compile('step:(\\d+), kl_div:([-\\d.eE+]+), ncl:([-\\d.eE+]+), cost:([-\\d.eE+]+)')

def _git_rev():
    try:
        rev = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
        dirty = subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
        return rev + ('-dirty' if dirty else '')
    except Exception:
        return 'unknown'

def _write_csv(path, rows, columns=None):
    import csv
    if not rows:
        return 0
    columns = columns or list(rows[0].keys())
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, '') for k in columns})
    return len(rows)

def collect_bench(test_dir, out_dir):
    path = os.path.join(test_dir, 'opt_bench.npz')
    if not os.path.exists(path):
        print(f'[skip] {path} missing')
        return ([], [], [])
    d = np.load(path, allow_pickle=True)

    def _json(key):
        return json.loads(str(d[key])) if key in d.files else []
    (metrics, sweep, grid) = (_json('metrics_json'), _json('sweep_json'), _json('grid_json'))
    _write_csv(os.path.join(out_dir, 'bench_metrics.csv'), metrics)
    _write_csv(os.path.join(out_dir, 'bench_sweep.csv'), sweep)
    _write_csv(os.path.join(out_dir, 'bench_grid.csv'), grid)
    with open(os.path.join(out_dir, 'bench_config.json'), 'w', encoding='utf-8') as fh:
        json.dump(_json('config_json'), fh, indent=2, ensure_ascii=False)
    print(f'[ok] bench: {len(metrics)} arms / {len(sweep)} sweep / {len(grid)} grid')
    return (metrics, sweep, grid)

def collect_iter(test_dir, out_dir):
    path = os.path.join(test_dir, 'opt_iter_fastsa.npz')
    if not os.path.exists(path):
        print(f'[skip] {path} missing')
        return []
    d = np.load(path, allow_pickle=True)
    recs = [dict(r) for r in d['records']]
    cols = ['round', 'n_unique', 'E_mean', 'pool_mean_93', 'pool_mean_74', 'topk_mean_93', 'topk_min_93', 'topk_max_93', 'topk_mean_74', 'd93', 'd74', 'topk_hamming', 'topk_clusters', 'topk_novelty', 'overlap_prev', 'seconds']
    _write_csv(os.path.join(out_dir, 'iter_records.csv'), recs, cols)
    meta = dict(om93=float(d['om93']), om74=float(d['om74'])) if 'om93' in d.files else {}
    print(f"[ok] iter: {len(recs)} rounds (origin 93={meta.get('om93', float('nan')):.4f} / 74={meta.get('om74', float('nan')):.4f})")
    return recs

def collect_train(test_dir, out_dir):
    rows = []
    for name in sorted(os.listdir(test_dir)):
        arm_dir = os.path.join(test_dir, name)
        loss_txt = os.path.join(arm_dir, 'loss.txt')
        if not (name.startswith('opt_train_') and os.path.exists(loss_txt)):
            continue
        arm = name[len('opt_train_'):]
        with open(loss_txt, encoding='utf-8') as fh:
            for line in fh:
                m = LOSS_RE.search(line)
                if m:
                    rows.append(dict(arm=arm, step=int(m.group(1)), kl_div=float(m.group(2)), ncl=float(m.group(3)), cost=float(m.group(4))))
    _write_csv(os.path.join(out_dir, 'train_curves.csv'), rows)
    print(f"[ok] train: {len(rows)} steps over {len({r['arm'] for r in rows})} arms")
    return rows

def write_digest(out_dir, metrics, iter_recs, train_rows, test_dir):

    def md_table(rows, cols, fmt='{:.4f}'):
        header = '| ' + ' | '.join(cols) + ' |'
        sep = '|' + '|'.join(['---'] * len(cols)) + '|'
        body = []
        for r in rows:
            cells = []
            for c in cols:
                v = r.get(c, '')
                cells.append(fmt.format(v) if isinstance(v, float) else str(v))
            body.append('| ' + ' | '.join(cells) + ' |')
        return '\n'.join([header, sep] + body)
    lines = ['# results_digest - result summary', '', f' - generated: {dt.datetime.now():%Y-%m-%d %H:%M}  | source revision: `{_git_rev()}`', f'- source：`{os.path.relpath(test_dir, ROOT)}/`(npz and checkpoints are not committed; rebuild with the README commands)', '- This directory contains only metrics and configs, not sample arrays; full pools are in local test/*.npz.', '']
    if metrics:
        cols = [c for c in ['name', 'n', 'unique_ratio', 'hamming_mean', 'clusters', 'novelty_mean', 'energy_mean', 'score93_mean', 'score74_mean', 'top93_mean', 'top74_mean', 'elapsed'] if c in metrics[0]]
        lines += ['## 1) Sampling benchmark (opt_bench.npz)', '', md_table(metrics, cols), '', '`top93/top74` = mean fold74 score of the fold93-selected top-k (held-out check).', '']
    if iter_recs:
        cols = [c for c in ['round', 'n_unique', 'pool_mean_93', 'topk_mean_93', 'topk_mean_74', 'd74', 'topk_hamming', 'topk_clusters', 'topk_novelty', 'overlap_prev', 'seconds'] if c in iter_recs[0]]
        lines += ['## 2) fastsa/fastsa three-round iteration (opt_iter_fastsa.npz)', '', md_table(iter_recs, cols), '', 'Check held-out fold74 and the stability of Hamming/clusters; fold93 self-reinforces and is not conclusive.', '']
    if train_rows:
        summary = {}
        for r in train_rows:
            summary.setdefault(r['arm'], []).append(r)
        rows = [dict(arm=a, steps=len(v), cost_first=round(v[0]['cost'], 3), cost_last=round(v[-1]['cost'], 3)) for (a, v) in summary.items()]
        lines += ['## 3) Training curves (loss.txt per arm)', '', md_table(rows, ['arm', 'steps', 'cost_first', 'cost_last']), '', 'Full curves are in `train_curves.csv` (step x kl_div/ncl/cost).', '']
    with open(os.path.join(out_dir, 'DIGEST.md'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    print(f"[ok] wrote {os.path.join(out_dir, 'DIGEST.md')}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test-dir', default=os.path.join(ROOT, 'test'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'results_digest'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    (metrics, _, _) = collect_bench(args.test_dir, args.out)
    iter_recs = collect_iter(args.test_dir, args.out)
    train_rows = collect_train(args.test_dir, args.out)
    if not (metrics or iter_recs or train_rows):
        sys.exit(f'{args.test_dir} has no artefacts to summarize; run an opt_bench driver first.')
    write_digest(args.out, metrics, iter_recs, train_rows, args.test_dir)
if __name__ == '__main__':
    main()
