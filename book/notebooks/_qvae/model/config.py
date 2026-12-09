# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import torch.nn as nn

class Config:

    def __init__(self, model_type='QVAE', **kwargs):
        self.type = model_type
        self.activation_fct = nn.ReLU()
        if model_type == 'QVAE':
            self.encoder_hidden_nodes = [512]
            self.decoder_hidden_nodes = [512]
            self.num_latent_units = 256
            self.dist_beta = 10.0
            self.kl_beta = 1e-06
            self.bm_type = 'rbm'
            self.sampler_type = 'sa'
            self.loss_type = 'bernoulli'
            self.weight_decay = 0.01
        elif model_type == 'CellQVAE':
            self.encoder_hidden_nodes = [512]
            self.decoder_hidden_nodes = [512]
            self.num_latent_units = 256
            self.dist_beta = 10.0
            self.kl_beta = 1e-05
            self.bm_type = 'bm'
            self.sampler_type = 'sa'
            self.loss_type = 'bernoulli'
            self.weight_decay = 0.01
            self.hidden_dim = 512
            self.normalization_method = 'layer'
        else:
            raise ValueError(f'Unsupported model type: {model_type}')
        self.name = kwargs.get('name', 'mnist')
        self.data_path = kwargs.get('data_path', './data')
        self.batch_size = kwargs.get('batch_size', 256)
        self.num_epochs = kwargs.get('num_epochs', 50)
        self.lr = kwargs.get('lr', 0.0008)
        self.bm_lr = kwargs.get('bm_lr', 0.0008)
        self.use_cuda = kwargs.get('use_cuda', False)
        self.feature_type = kwargs.get('feature_type', 'q')
        self.run_tsne = kwargs.get('run_tsne', False)
        self.compute_energy = kwargs.get('compute_energy', False)
        self.num_train_samples = kwargs.get('num_train_samples', 60000)
        self.num_test_samples = kwargs.get('num_test_samples', 10000)
        self.output_dir = kwargs.get('output_dir', None)
        self.classifier_kwargs = kwargs.get('classifier_kwargs', {})
        for (key, value) in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)

    def __repr__(self):
        attrs = {k: v for (k, v) in self.__dict__.items() if not k.startswith('_')}
        return f'Config({attrs})'
