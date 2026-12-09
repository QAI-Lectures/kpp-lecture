# RBM feature learning

## Task

The example classifies handwritten digits from `sklearn.load_digits()` (8×8 = 64 pixels, 1,797 images). Raw pixels are a weak representation; an RBM is trained **without labels** to learn a hidden representation, which is then passed to a linear classifier. The DBN extension is out of scope here.

## Why an RBM helps

An RBM is a bipartite energy model with visible units $v$ and hidden units $h$:

$$
E(v,h)=-v^\top W h-b^\top v-c^\top h .
$$

Because there are no intra-layer connections, $p(h_j=1\mid v)=\sigma(W_jv+c_j)$ and $p(v_i=1\mid h)=\sigma(W_i^\top h+b_i)$. Contrastive divergence adjusts $W$ so that the hidden units become a compact code of the input distribution. The classifier then sees features rather than pixel intensities.

## Training loop

1. Split the digits, then augment **only the training set** by four translations.
2. Fit an `RBMRunner`-style estimator: alternate a positive phase (data-driven hidden probabilities) and a negative phase (a sample from the configured solver).
3. Call `transform()` to obtain hidden-unit features.
4. Fit `LogisticRegression` on those features and compare with a raw-pixel baseline.

The solver can be changed without altering the surrounding scikit-learn pipeline: `RBMRunner` implements `fit` and `transform`. The published quick start uses the classical simulated-annealing path.

## What to look for

- The learned weights can be shown as stroke-like filters over the 8×8 grid.
- The confusion matrix shows which digit pairs the learned features confuse.
- The accuracy comparison is a teaching diagnostic, not a benchmark claim. Values come from the recorded run of the notebook, not from source slides.

## Where to go next

- **Code walkthrough** → `Code walkthroughs / RBM digits`.
- **Runnable notebook** → `Quick start / RBM digits`.
- **Upstream source** → [KPP on GitHub](https://github.com/qboson/kaiwu-pytorch-plugin).
