# QVAE MNIST

This page explains the model and pipeline code called by the quick-start page. It follows
the upstream `example/qvae_mnist` project. Generation and representation learning are in
scope; anomaly-detection and single-cell variants are not.

## Model architecture

`BasicEncoder` maps a flattened image to the parameters of a discrete latent code. The
code follows the DVAE++ construction: a Bernoulli variable `z` and an exponential
smoothing variable `zeta`. `BasicDecoder` maps `(z, zeta)` back to image space.

`MnistQVAE` combines them with a Boltzmann-machine prior over the latent code:

```python
class MnistQVAE(QVAE):
    def __init__(self, config, ...):
        self.encoder = BasicEncoder(...)
        self.decoder = BasicDecoder(...)
        self.bm_prior = create_bm(...)
```

The training objective is a reconstruction term plus a BM-energy term. Positive codes come
from the encoder; negative codes are drawn from the prior. The BM prior is updated on
detached codes so it learns the aggregate latent distribution.

## Trainer and tuner

`Trainer` loads MNIST, creates the model, and alternates two updates inside each epoch:

1. update encoder and decoder from the Q-ELBO;
2. update the BM prior from latent codes detached from the encoder.

`ModelTuner` owns the optimisers and the step functions. The quick-start call is:

```python
trainer.train(run_tsne=True, generate_animation=False, tsne_interval=5)
```

`t-SNE` is kept; the GIF animation is disabled because the site is static.

## Feature extraction

`FeatureExtractor` exposes the latent representation used downstream:

```python
features = trainer.extract_features(loader, feature_type="q")
```

`feature_type='q'` returns the discrete latent code; `zeta` is the alternative smoothed
representation. The quick-start page uses `q`.

## Downstream classifier and full pipeline

`MLPClassifier` is a scikit-learn-style estimator with configurable hidden dimensions,
learning rate, batch size and epochs. It is fitted on features extracted from the training
loader and scored on features from the test loader.

`get_full_pipeline(config)` wraps the complete workflow:

```python
pipeline = get_full_pipeline(config=config)
pipeline.fit(X_train_raw, y_train_raw)
accuracy = pipeline.score(X_test_raw, y_test_raw)
```

Internally it trains the Q-VAE, extracts features and trains the MLP classifier. This is
the second path shown in the quick-start page.

## Diagnostics

- `generate_qvae_images()` draws a generation grid from the trained decoder.
- `generate_qvae_samples()` and `evaluate_qvae_fid()` compute FID against real test images.
- `get_real_images()` supplies the reference set.
- t-SNE and loss curves come from the trainer.

All displayed values are outputs of the recorded run; no cached FID or accuracy figure is
copied from the source project.

## Where to go next

- **Explanation** → `Concepts / Q-VAE on MNIST`.
- **Runnable code** → `Quick start / QVAE MNIST`.
- **Upstream source** → [KPP on GitHub](https://github.com/qboson/kaiwu-pytorch-plugin).

Code excerpts are derived from QBoson upstream sources under Apache-2.0.
