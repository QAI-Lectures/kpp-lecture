# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import os
from datetime import datetime
import torch

class Saver:

    def __init__(self, log_path='./log'):
        self.log_path = log_path
        if not os.path.exists(log_path):
            os.makedirs(log_path)

    def save_info(self, model, save_path, output_i, time):
        save_path = os.path.join(save_path, f'rbm_model{output_i}.pth')
        print(f'time: {time}, save_path: {save_path}')
        torch.save(model, save_path)

    def output_loss(self, output_i, kl_div, ncl, func):
        print(f'step:{output_i}, kl_div:{kl_div}, ncl:{ncl}, cost:{func}')
        with open(os.path.join(self.log_path, 'loss.txt'), 'a', encoding='utf8') as f:
            f.write(f'step:{output_i}, kl_div:{kl_div}, ncl:{ncl}, cost:{func}\n')
