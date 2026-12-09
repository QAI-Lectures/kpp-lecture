# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import torch
import numpy as np
import random
import time
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
seed = 17171
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
random.seed(seed)
np.random.seed(seed)
from rbm_digits import RBMRunner
import kaiwu as kw
import kaiwu.common

def train_classifier(n_iter=2, use_cim=False):
    logistic = LogisticRegression(random_state=42)
    rbm = RBMRunner(n_components=128, learning_rate=0.1, batch_size=32, n_iter=n_iter, verbose=True, plot_img=False, random_state=seed, use_cim=use_cim)
    (X_train, X_test, y_train, y_test) = rbm.load_data(plot_img=True)
    classifier = Pipeline(steps=[('rbm', rbm), ('logistic', logistic)])
    logistic.C = 500.0
    logistic.max_iter = 1000
    start_time = time.time()
    classifier.fit(X_train, y_train)
    training_time = time.time() - start_time
    print(f'RBM Pipline training completed in {training_time:.2f} seconds')
    logistic_classifier = LogisticRegression(C=500.0, max_iter=1000, random_state=42)
    start_time = time.time()
    logistic_classifier.fit(X_train, y_train)
    training_time = time.time() - start_time
    print(f'Logistic regression training completed in {training_time:.2f} seconds')
    pip_pred = classifier.predict(X_test)
    pip_acc = accuracy_score(y_test, pip_pred)
    print('\nLogistic regression using RBM features:\n%s\n' % classification_report(y_test, pip_pred))
    print(f'Test Accuracy: {pip_acc:.4f}')
    log_pred = logistic_classifier.predict(X_test)
    log_acc = accuracy_score(y_test, log_pred)
    print('\nLogistic regression using raw pixel features:\n%s\n' % classification_report(y_test, log_pred))
    print(f'Test Accuracy: {log_acc:.4f}')
    return (rbm, y_test, log_pred)
