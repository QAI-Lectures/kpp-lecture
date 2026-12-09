# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
from torch import nn
import kaiwu as kw
import kaiwu.common
from kaiwu.classical import SimulatedAnnealingOptimizer
from kaiwu.torch_plugin import RestrictedBoltzmannMachine, BoltzmannMachine, QVAE
from kaiwu.cim import CIMOptimizer
from kaiwu.torch_plugin._kaiwu_compat import PrecisionReducer
from .networks import BasicEncoder, BasicDecoder

class MnistQVAE(QVAE):

    def __init__(self, input_dimension, activation_fct, config):
        super().__init__(input_dimension, activation_fct, config)
        self._model_type = 'QVAE'

    def _create_encoder(self):
        enc_nodes = [self._input_dimension] + self.config.encoder_hidden_nodes + [self._latent_dimensions]
        node_pairs = [(enc_nodes[i], enc_nodes[i + 1]) for i in range(len(enc_nodes) - 1)]
        return BasicEncoder(node_sequence=node_pairs, activation_fct=self._activation_fct, weight_decay=self.weight_decay)

    def _create_decoder(self):
        dec_nodes = [self._latent_dimensions] + self.config.decoder_hidden_nodes + [self._input_dimension]
        node_pairs = [(dec_nodes[i], dec_nodes[i + 1]) for i in range(len(dec_nodes) - 1)]
        return BasicDecoder(node_sequence=node_pairs, activation_fct=self._activation_fct, output_activation_fct=nn.Identity(), weight_decay=self.weight_decay)

    def _create_bm(self):
        n_vis = self._latent_dimensions // 2
        n_hid = self._latent_dimensions - n_vis
        bm_type = getattr(self.config, 'bm_type', 'rbm')
        if bm_type == 'rbm':
            bm = RestrictedBoltzmannMachine(num_visible=n_vis, num_hidden=n_hid)
        elif bm_type == 'bm':
            bm = BoltzmannMachine(num_nodes=self._latent_dimensions)
        else:
            raise ValueError(f'Unsupported bm type: {bm_type}')
        return bm

    def _create_sampler(self, sampler_type=None):
        sampler_type = sampler_type or getattr(self.config, 'sampler_type', 'sa')
        if sampler_type == 'cim':
            kw.common.CheckpointManager.save_dir = './tmp'
            sampler = CIMOptimizer(task_name='qvae_sampling', wait=True)
            sampler = PrecisionReducer(sampler, precision=8, truncated_precision=10, target_bits=550, only_feasible_solution=False)
        elif sampler_type == 'sa':
            sampler = SimulatedAnnealingOptimizer(alpha=0.95)
        else:
            raise ValueError(f'Unsupported sampler type: {sampler_type}')
        return sampler
