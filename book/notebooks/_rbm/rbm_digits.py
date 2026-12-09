# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import os
import numpy as np
from scipy.ndimage import shift
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils import gen_even_slices
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix
import torch
from torch.optim import SGD
import kaiwu as kw
import kaiwu.common
from kaiwu.torch_plugin import RestrictedBoltzmannMachine
from kaiwu.classical import SimulatedAnnealingOptimizer
from kaiwu.cim import CIMOptimizer
from kaiwu.torch_plugin._kaiwu_compat import PrecisionReducer

def _ensure_result_dir():
    os.makedirs('results', exist_ok=True)

class RBMRunner(TransformerMixin, BaseEstimator):

    def __init__(self, n_components=256, *, learning_rate=0.1, batch_size=100, n_iter=30, verbose=False, plot_img=False, random_state=None, use_cim=False):
        self.n_components = n_components
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.n_iter = n_iter
        self.verbose = verbose
        self.plot_img = plot_img
        self.random_state = random_state
        if use_cim:
            kw.common.CheckpointManager.save_dir = './tmp'
            sampler = CIMOptimizer(task_name='test_kpp', wait=True)
            self.sampler = PrecisionReducer(sampler, precision=8, truncated_precision=10, target_bits=550, only_feasible_solution=False)
            print('Using CIM optimizer')
        else:
            self.sampler = SimulatedAnnealingOptimizer(alpha=0.999, size_limit=100)
            print('Using Simulated Annealing optimizer')
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.rbm = None

    def gen_digits_image(self, X, size=8):
        plt.rcParams['image.cmap'] = 'gray'
        digits = X.reshape(20, size, size)
        image = np.hstack(digits)
        return image

    def fit(self, X, y=None):
        rbm = RestrictedBoltzmannMachine(X.shape[1], self.n_components)
        rbm.to(self.device)
        self.rbm = rbm
        opt_rbm = SGD(rbm.parameters(), lr=self.learning_rate)
        n_samples = X.shape[0]
        n_batches = int(np.ceil(float(n_samples) / self.batch_size))
        batch_slices = list(gen_even_slices(n_batches * self.batch_size, n_batches, n_samples=n_samples))
        X_torch = torch.FloatTensor(X).to(self.device)
        idx = 0
        for iteration in range(1, self.n_iter + 1):
            for (step, batch_slice) in enumerate(batch_slices):
                idx += 1
                x = X_torch[batch_slice]
                x = rbm.get_hidden(x)
                s = rbm.sample(self.sampler)
                opt_rbm.zero_grad()
                w_weight_decay = 0.02 * torch.sum(rbm.quadratic_coef ** 2)
                b_weight_decay = 0.05 * torch.sum(rbm.linear_bias ** 2)
                objective = rbm.objective(x, s) + w_weight_decay + b_weight_decay
                objective.backward()
                opt_rbm.step()
                if self.verbose:
                    print(f'Iteration {idx}, Objective: {objective.item():.6f}')
                    if (idx - 1) % 20 == 0:
                        print(f'jmean {torch.abs(rbm.quadratic_coef).mean()} jmax {torch.abs(rbm.quadratic_coef).max()}')
                        print(f'hmean {torch.abs(rbm.linear_bias).mean()} hmax {torch.abs(rbm.linear_bias).max()}')
                        if self.plot_img:
                            display_samples = rbm.sample(self.sampler).cpu().numpy()[:20, :rbm.num_visible]
                            plt.figure(figsize=(16, 2))
                            plt.imshow(self.gen_digits_image(display_samples, 8))
                            plt.title(f'Generated samples at iteration {iteration}')
                            plt.show()
                            (_, axes) = plt.subplots(1, 2)
                            axes[0].imshow(rbm.quadratic_coef.detach().cpu().numpy())
                            axes[1].imshow(rbm.quadratic_coef.grad.detach().cpu().numpy())
                            plt.tight_layout()
                            plt.show()
        return self

    def translate_image(self, image, direction):
        if direction == 'up':
            return shift(image, [-1, 0], mode='constant', cval=0)
        elif direction == 'down':
            return shift(image, [1, 0], mode='constant', cval=0)
        elif direction == 'left':
            return shift(image, [0, -1], mode='constant', cval=0)
        elif direction == 'right':
            return shift(image, [0, 1], mode='constant', cval=0)
        else:
            raise ValueError("Invalid direction. Use 'up', 'down', 'left', or 'right'.")

    def load_data(self, plot_img=False):
        digits = load_digits()
        images = digits.images
        labels = digits.target
        (train_images, test_images, train_labels, y_test) = train_test_split(images, labels, test_size=0.2, random_state=42)
        expanded_images = []
        expanded_labels = []
        for (image, label) in zip(train_images, train_labels):
            expanded_images.append(image)
            expanded_labels.append(label)
            for direction in ['up', 'down', 'left', 'right']:
                translated_image = self.translate_image(image, direction)
                expanded_images.append(translated_image)
                expanded_labels.append(label)
        expanded_images = np.array(expanded_images)
        expanded_labels = np.array(expanded_labels)
        if plot_img:
            plt.figure(figsize=(16, 9))
            for index in range(5):
                plt.subplot(1, 5, index + 1)
                plt.imshow(expanded_images[index], origin='lower', cmap='gray')
                plt.title('Training: %i\n' % expanded_labels[index], fontsize=18)
        X_train = expanded_images.reshape((len(expanded_images), -1))
        X_test = test_images.reshape((len(test_images), -1))
        y_train = expanded_labels
        scaler = MinMaxScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        return (X_train, X_test, y_train, y_test)

    def transform(self, X):
        if self.rbm is None:
            raise ValueError('RBM model not trained yet. Call fit first.')
        X_torch = torch.FloatTensor(X).to(self.device)
        with torch.no_grad():
            hidden_output = self.rbm.get_hidden(X_torch)
            features = hidden_output[:, self.rbm.num_visible:]
        return features.cpu().numpy()

    def plot_images(self, images, labels, title='Reconstructed Images', save_as='qbm_reconstructed_images', save_pdf=False):
        if self.rbm is None:
            raise ValueError('RBM model not trained yet. Call fit first.')
        with torch.no_grad():
            images = images.to(self.device)
            images_binary = (images > 0.5).float()
            hidden_activations = self.rbm.get_hidden(images_binary)
            reconstructions = self.rbm.sample(self.sampler)[:, :self.rbm.num_visible]
        num_samples = len(images)
        (fig, axes) = plt.subplots(2, num_samples, gridspec_kw={'wspace': 0, 'hspace': 0.1}, figsize=(2 * num_samples, 4))
        if num_samples > 0:
            axes[0, 0].text(-2, 3, 'original', size=15, verticalalignment='center', rotation=-270)
            axes[1, 0].text(-2, 2, 'reconstructed', size=15, verticalalignment='center', rotation=-270)
        for n in range(num_samples):
            axes[0, n].imshow(images[n].view(8, 8).cpu().numpy(), cmap=plt.cm.gray)
            axes[1, n].imshow(reconstructions[n].view(8, 8).cpu().numpy(), cmap=plt.cm.gray)
            axes[0, n].set_title(f'Label: {labels[n]}', fontsize=18)
            axes[0, n].axis('off')
            axes[1, n].axis('off')
        if save_pdf:
            _ensure_result_dir()
            plt.savefig(f'results/{save_as}.pdf', dpi=300, bbox_inches='tight', format='pdf')
        plt.show()

    def plot_weights(self, save_as='qbm_weights', save_pdf=False):
        weights = self.rbm.quadratic_coef.detach().cpu().numpy()
        (fig, axes) = plt.subplots(8, 16, gridspec_kw={'wspace': 0.1, 'hspace': 0.1}, figsize=(16, 7))
        fig.suptitle(f'{self.n_components} components extracted by QBM', fontsize=16)
        fig.subplots_adjust()
        for (i, ax) in enumerate(axes.flatten()):
            if i < weights.shape[1]:
                ax.imshow(weights[:, i].reshape(8, 8), cmap=plt.cm.gray)
            ax.axis('off')
        if save_pdf:
            _ensure_result_dir()
            plt.savefig(f'results/{save_as}.pdf', dpi=300, bbox_inches='tight', format='pdf')
        plt.show()

    def plot_confusion_matrix(self, y_true, y_pred, title_suffix='', save_pdf=False):
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix ({title_suffix})', fontsize=18)
        plt.xlabel('Predicted Label', fontsize=16)
        plt.ylabel('True Label', fontsize=16)
        if save_pdf:
            _ensure_result_dir()
            plt.savefig(f'results/rbm_confusion_matrix_{title_suffix}.pdf', dpi=300, bbox_inches='tight', format='pdf')
        plt.tight_layout()
        plt.show()
