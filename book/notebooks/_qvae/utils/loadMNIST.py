# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.datasets import MNIST, FashionMNIST, KMNIST
import logging
logger = logging.getLogger(__name__)

def loadMNIST(name='mnist', data_path='./data', batch_size=100, num_evts_train=60000, num_evts_test=10000, use_cuda=False):
    dataset_map = {'mnist': MNIST, 'fashion-mnist': FashionMNIST, 'kmnist': KMNIST}
    dataset_class = dataset_map[name]
    transform = transforms.Compose([transforms.ToTensor(), transforms.Lambda(lambda x: x.view(-1))])
    logger.info(f'Loading MNIST dataset from {data_path}')
    train_data = dataset_class(root=data_path, train=True, download=True, transform=transform)
    test_data = dataset_class(root=data_path, train=False, download=True, transform=transform)
    kwargs = {'num_workers': 0, 'pin_memory': True} if use_cuda else {'num_workers': 0}
    if num_evts_train < len(train_data):
        indices = torch.randperm(len(train_data))[:num_evts_train]
        train_data = Subset(train_data, indices)
        logger.info(f'Using subset of {num_evts_train} training samples')
    if num_evts_test < len(test_data):
        indices = torch.randperm(len(test_data))[:num_evts_test]
        test_data = Subset(test_data, indices)
        logger.info(f'Using subset of {num_evts_test} test samples')
    train_loader = DataLoader(dataset=train_data, batch_size=batch_size, shuffle=True, **kwargs)
    test_loader = DataLoader(dataset=test_data, batch_size=batch_size, shuffle=False, **kwargs)
    logger.info(f'Training samples: {len(train_loader.dataset)}')
    logger.info(f'Test samples: {len(test_loader.dataset)}')
    logger.info(f'Batch size: {batch_size}')
    return (train_loader, test_loader)

class MNISTDataLoader:

    def __init__(self, batch_size=100, num_evts_train=60000, num_evts_test=10000, data_path='./data'):
        self.batch_size = batch_size
        self.num_evts_train = num_evts_train
        self.num_evts_test = num_evts_test
        self.data_path = data_path
        self.train_loader = None
        self.test_loader = None

    def load(self):
        (self.train_loader, self.test_loader) = loadMNIST(batch_size=self.batch_size, num_evts_train=self.num_evts_train, num_evts_test=self.num_evts_test, data_path=self.data_path)
        return (self.train_loader, self.test_loader)

    def get_input_size(self):
        if self.train_loader is None:
            raise ValueError('Data not loaded yet. Call load() first.')
        (sample_batch, _) = next(iter(self.train_loader))
        if isinstance(sample_batch, list):
            return [data.shape[1] for data in sample_batch]
        else:
            return sample_batch.shape[1]
if __name__ == '__main__':
    (train_loader, test_loader) = loadMNIST(batch_size=64, num_evts_train=1000, num_evts_test=200)
    for (data, labels) in train_loader:
        print(f'Batch data shape: {data.shape}')
        print(f'Batch labels shape: {labels.shape}')
        print(f'Data range: [{data.min():.3f}, {data.max():.3f}]')
        break
