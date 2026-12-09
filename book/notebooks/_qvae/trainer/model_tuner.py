# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import os
import torch
import numpy as np
from utils.logging import get_logger
from utils.exception import ValueError, TypeError
logger = get_logger(__name__)
logger.setLevel('WARNING')

class ModelTuner(object):

    def __init__(self, config=None):
        self._config = config
        self._model = None
        self._optimiser = None
        self._vae_optimiser = None
        self._bm_optimiser = None
        self._use_two_optimisers = False
        self.train_loader = None
        self.test_loader = None
        self.outpath = ''
        self.infile = ''

    def save_model(self, config_string='test'):
        logger.info('Saving Model')
        f = open(os.path.join(self.outpath, 'model_{0}.pt'.format(config_string)), 'wb')
        torch.save(self._model.state_dict(), f)
        f.close()
        return

    def save_rbm(self, config_string='test'):
        logger.info('Saving RBM')
        f = open(os.path.join(self.outpath, 'rbm_{0}.pt'.format(config_string)), 'wb')
        print(self._model.prior)
        torch.save(self._model.prior, f)
        f.close()
        return

    def register_model(self, model):
        logger.debug('Register Model')
        self._model = model
        return

    def register_optimiser(self, optimiser):
        logger.debug('Register Model')
        self._optimiser = optimiser
        self._use_two_optimisers = False
        return

    def register_two_optimisers(self, vae_optimiser, bm_optimiser):
        logger.debug('Register Model')
        self._vae_optimiser = vae_optimiser
        self._bm_optimiser = bm_optimiser
        self._use_two_optimisers = True
        return

    def register_dataLoaders(self, train_loader, test_loader):
        self.train_loader = train_loader
        self.test_loader = test_loader
        return

    def get_input_dimension(self):
        assert self.train_loader is not None, 'Trying to retrieve datapoint from empty train loader'
        return self.train_loader.get_input_size()

    def get_train_dataset_mean(self):
        assert self.train_loader is not None, 'Trying to retrieve datapoint from empty train loader'
        input_dimension = self.get_input_dimension()
        imgPerLayer = {}
        for i in range(0, len(input_dimension)):
            imgPerLayer[i] = []
        for (i, (data, _)) in enumerate(self.train_loader.dataset):
            for (l, d) in enumerate(data):
                imgPerLayer[l].append(d.view(-1, input_dimension[l]))
        means = []
        for (l, imgList) in imgPerLayer.items():
            means.append(torch.mean(torch.stack(imgList), dim=0))
        return means

    def load_model(self, set_eval=True):
        logger.info('Loading Model')
        self._model.load_state_dict(torch.load(self.infile))
        if set_eval:
            self._model.eval()
        return

    def train(self, epoch):
        logger.info('Training Model')
        self._model.train()
        device = next(self._model.parameters()).device
        total_train_loss = 0
        for (batch_idx, (inputData, label)) in enumerate(self.train_loader):
            inputData = inputData.to(device)
            if self._use_two_optimisers:
                self._vae_optimiser.zero_grad()
            else:
                self._optimiser.zero_grad()
            if self._config.type == 'QVAE':
                (output_logits, posterior, q, zeta) = self._model(inputData)
                train_loss = self._model.loss(inputData, output_logits, posterior)
            else:
                logger.debug('ERROR Unknown Model Type')
                raise NotImplementedError
            train_loss.backward()
            if self._use_two_optimisers:
                self._vae_optimiser.step()
            else:
                self._optimiser.step()
            if self._use_two_optimisers and self._config.type in ['QVAE', 'CellQVAE']:
                self._bm_optimiser.zero_grad()
                bm_loss = self._model.bm_loss(q.detach(), getattr(self._config, 'weight_decay', 0.0))
                bm_loss.backward()
                self._bm_optimiser.step()
                total_train_loss += train_loss.item() + bm_loss.item()
            else:
                total_train_loss += train_loss.item()
            if batch_idx % 100 == 0:
                logger.info('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(epoch, batch_idx * len(inputData), len(self.train_loader.dataset), 100.0 * batch_idx / len(self.train_loader), train_loss.data.item() / len(inputData)))
        total_train_loss /= len(self.train_loader.dataset)
        logger.info('Train Loss: {0}'.format(total_train_loss))
        return total_train_loss

    def test(self):
        logger.info('Testing Model')
        self._model.eval()
        test_loss = 0
        zeta_list = None
        label_list = None
        device = next(self._model.parameters()).device
        with torch.no_grad():
            for (batch_idx, (inputData, label)) in enumerate(self.test_loader):
                inputData = inputData.to(device)
                if self._config.type == 'QVAE':
                    (output_logits, posterior, q, zeta) = self._model(inputData)
                    test_loss += self._model.loss(inputData, output_logits, posterior)
                    outputData = torch.sigmoid(output_logits)
        test_loss /= len(self.test_loader.dataset)
        logger.info('Test Loss: {0}'.format(test_loss))
        return (test_loss, inputData, outputData, label_list)
