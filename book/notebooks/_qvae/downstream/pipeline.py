# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
from datetime import datetime
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from model import Config
from trainer import Trainer
from downstream import MLPClassifier

def get_full_pipeline(config):
    if config.output_dir is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        config.output_dir = f'./output/pipeline_{timestamp}'
    qvae_transformer = PipelineTransformer(config)
    classifier_kwargs = getattr(config, 'classifier_kwargs', {})
    clf = MLPClassifier(save_path=config.output_dir, **classifier_kwargs)
    return Pipeline([('qvae', qvae_transformer), ('classifier', clf)])

class PipelineTransformer:

    def __init__(self, config):
        self.config = config
        self.trainer = None
        self.extractor = None
        self.model = None

    def fit(self, X, y=None):
        if y is None:
            y = np.zeros(X.shape[0], dtype=int)
        (X_train, X_val, y_train, y_val) = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        self.trainer = Trainer(config=self.config, custom_train_data=(X_train, y_train), custom_test_data=(X_val, y_val))
        (self.model, _, _) = self.trainer.train(run_tsne=self.config.run_tsne, compute_energy=self.config.compute_energy)
        return self

    def transform(self, X):
        if self.trainer is None:
            raise ValueError('Model not trained. Call fit() first.')
        x_tensor = torch.FloatTensor(X)
        dummy_labels = torch.zeros(len(X), dtype=torch.long)
        dataset = TensorDataset(x_tensor, dummy_labels)
        loader = DataLoader(dataset, batch_size=self.config.batch_size, shuffle=False)
        (features, _) = self.trainer.extract_features(loader, feature_type=self.config.feature_type)
        return features.numpy()
