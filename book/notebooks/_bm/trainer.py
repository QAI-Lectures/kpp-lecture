# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import time
import math
import torch
import torch.multiprocessing as mp
from torch.optim.lr_scheduler import LambdaLR
import kaiwu as kw
import kaiwu.common
from kaiwu.torch_plugin import BoltzmannMachine
import matplotlib.pyplot as plt

class CosineScheduleWithWarmup(LambdaLR):

    def __init__(self, optimizer, num_warmup_steps, num_training_steps, num_cycles=0.5, last_epoch=-1):
        self.num_warmup_steps = num_warmup_steps
        self.num_training_steps = num_training_steps
        self.num_cycles = num_cycles
        super(CosineScheduleWithWarmup, self).__init__(optimizer, self.lr_lambda, last_epoch)

    def lr_lambda(self, current_step):
        if current_step < self.num_warmup_steps:
            return float(current_step) / float(max(1, self.num_warmup_steps))
        descent_steps = float(max(1, self.num_training_steps - self.num_warmup_steps))
        progress = float(current_step - self.num_warmup_steps) / descent_steps
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * float(self.num_cycles) * 2.0 * progress)))

def process_solve_graph_worker(params):
    (bm_shared, sampler, s_visible_chunk, num_output) = params
    kw.common.set_log_level('ERROR')
    with torch.no_grad():
        state_v_chunk = bm_shared.condition_sample(sampler, s_visible_chunk).detach()
        state_vi_chunk = bm_shared.condition_sample(sampler, s_visible_chunk[:, :-num_output]).detach()
    return (state_v_chunk, state_vi_chunk)

class Trainer:

    def __init__(self, data, saver, worker, num_visible=100, num_hidden=10, num_output=10):
        self.data = data
        self.saver = saver
        self.worker = worker
        self.num_visible = num_visible
        self.num_hidden = num_hidden
        self.num_output = num_output
        self.learning_parameters = {'learning_rate': 0.001, 'weight_decay_rate': 0.0, 'momentum_rate': 0.0}
        self.bm_net = BoltzmannMachine(num_nodes=self.num_visible + self.num_hidden)
        if self.bm_net.device.type != 'cpu':
            self.bm_net_cpu = BoltzmannMachine(num_nodes=self.num_visible + self.num_hidden).to(torch.device('cpu'))
        else:
            self.bm_net_cpu = self.bm_net
        self.bm_net_cpu.share_memory()
        self.cost_param = {'alpha': 0.5, 'beta': 0.5}

    def set_cost_parameter(self, alpha, beta):
        self.cost_param = {'alpha': alpha, 'beta': beta}

    def _sync_gpu_to_cpu(self):
        if self.bm_net.device.type == 'cpu':
            return
        with torch.no_grad():
            for (cpu_p, gpu_p) in zip(self.bm_net_cpu.parameters(), self.bm_net.parameters()):
                cpu_p.copy_(gpu_p)

    def set_learning_parameters(self, learning_rate, weight_decay_rate, momentum_rate):
        self.learning_parameters = {'learning_rate': learning_rate, 'weight_decay_rate': weight_decay_rate, 'momentum_rate': momentum_rate}

    def train(self, max_steps, save_path, num_processes=1):
        optimizer = torch.optim.Adam(self.bm_net.parameters(), lr=self.learning_parameters['learning_rate'], weight_decay=self.learning_parameters['weight_decay_rate'])
        scheduler = CosineScheduleWithWarmup(optimizer, num_training_steps=max_steps, num_warmup_steps=int(max_steps / 20), num_cycles=0.5)
        t_start = time.time()
        step = 0
        self.saver.save_info(self.bm_net, save_path, 0, 0.0)
        pool = mp.Pool(processes=num_processes)
        while step < max_steps:
            for batch_data in self.data:
                if step >= max_steps:
                    break
                optimizer.zero_grad()
                step += 1
                state_all = self.bm_net.sample(self.worker).detach()
                self._sync_gpu_to_cpu()
                cpu_data = batch_data.cpu().share_memory_()
                chunks = torch.chunk(cpu_data, num_processes)
                sd_args = [(self.bm_net_cpu, self.worker, chunk, self.num_output) for chunk in chunks if chunk.size(0) > 0]
                all_results = pool.map(process_solve_graph_worker, sd_args)
                kl_divergence = torch.tensor(0.0, device=state_all.device)
                ncl = torch.tensor(0.0, device=state_all.device)
                combined_v = torch.cat([res[0] for res in all_results], dim=0).to(self.bm_net.device)
                combined_vi = torch.cat([res[1] for res in all_results], dim=0).to(self.bm_net.device)
                kl_divergence = self.bm_net.objective(combined_v, state_all)
                v_ncl = combined_v.clone()
                vi_ncl = combined_vi.clone()
                v_ncl[:, -self.num_output:] = 0.0
                vi_ncl[:, -self.num_output:] = 0.0
                ncl = self.bm_net.objective(v_ncl, vi_ncl)
                obj = self.cost_param['alpha'] * kl_divergence + (1 - self.cost_param['alpha']) * ncl
                obj.backward()
                if step % 10 == 0:
                    plt.figure(figsize=(8, 4))
                    plt.subplot(1, 2, 1)
                    plt.imshow(self.bm_net.quadratic_coef.detach().cpu().numpy())
                    plt.title('Weights')
                    plt.subplot(1, 2, 2)
                    plt.imshow(self.bm_net.quadratic_coef.grad.cpu().numpy())
                    plt.title('Gradients')
                    plt.show()
                optimizer.step()
                scheduler.step()
                self.saver.output_loss(step, kl_divergence.item(), ncl.item(), obj.item())
                if step % 10 == 0:
                    t_now = time.time()
                    self.saver.save_info(self.bm_net, save_path, step, t_now - t_start)
        pool.close()
        pool.join()
