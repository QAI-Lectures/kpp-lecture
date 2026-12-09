# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import torch

class FeatureExtractor:

    def __init__(self, qvae_model, feature_type='q'):
        self.model = qvae_model
        self.feature_type = feature_type
        self.device = next(qvae_model.parameters()).device

    def extract(self, dataloader, return_labels=True):
        self.model.eval()
        (features, labels) = ([], [])
        with torch.no_grad():
            for (data, label) in dataloader:
                data = data.to(self.device)
                (_, _, q, zeta) = self.model(data)
                if self.feature_type == 'q':
                    feat = q.cpu()
                elif self.feature_type == 'zeta':
                    feat = zeta.cpu()
                else:
                    raise ValueError("feature_type must be 'q' or 'zeta'")
                features.append(feat)
                if return_labels:
                    labels.append(label)
        features = torch.cat(features, dim=0)
        if return_labels:
            labels = torch.cat(labels, dim=0)
            return (features, labels)
        return features

    def transform(self, X):
        self.model.eval()
        if isinstance(X, np.ndarray):
            X_tensor = torch.FloatTensor(X).to(self.device)
        else:
            X_tensor = X.to(self.device)
        with torch.no_grad():
            (_, _, q, zeta) = self.model(X_tensor)
            if self.feature_type == 'q':
                feat = q.cpu().numpy()
            else:
                feat = zeta.cpu().numpy()
        return feat
