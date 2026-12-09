# Fully connected Boltzmann machines

## Why a full BM?

A restricted Boltzmann machine connects visible units only to hidden units. A **fully connected Boltzmann machine (BM)** also allows visible–visible and hidden–hidden couplings. It can therefore represent arbitrary pairwise correlations between positions, which matters when the data are short biological sequences.

The application discussed here is **small-sample sequence augmentation**: learn the distribution of a small set of candidate sequences and sample new ones that preserve its statistics.

## Energy model

For a joint configuration $(v,h)$ the BM assigns

$$
E(v,h)=-\sum_{i<j}W^{(v)}_{ij}v_iv_j-\sum_{i<j}W^{(h)}_{ij}h_ih_j-\sum_{i,j}W_{ij}v_ih_j-b^\top v-c^\top h .
$$

The visible distribution is the marginal $p(v)=\sum_h e^{-E(v,h)}/Z$. The partition function $Z$ is intractable, so training relies on sampling rather than exact likelihood.

## Training objective

The example combines two terms:

$$
\mathcal{L}=\alpha\,D_{\mathrm{KL}}+(1-\alpha)\,\mathcal{L}_{\mathrm{NCL}},\qquad \alpha=0.5 .
$$

The **positive phase** clamps a data sample and uses `condition_sample()` to obtain a compatible hidden configuration. The **negative phase** runs unconstrained `sample()` from the model. $D_{\mathrm{KL}}$ pushes the model toward the data; the non-contrastive term stabilises learning when the positive phase is only partially observed. The implementation uses an Adam optimiser with warm-up and a cosine schedule, with shared-memory workers for the positive phase.

## Workers, samplers and top-k iteration

The solver passed to the trainer acts as a **worker** in both phases. The example compares several workers (`sa`, `fastsa`, `gibbs`) and several samplers, then uses the best-performing configuration for a three-round top-k loop:

1. train the BM on the current candidate set;
2. sample a large pool and remove duplicates;
3. rank candidates with an **external domain scorer**;
4. keep the top-k candidates as the next training set.

The BM itself does not know which sequences are “good”. The separation between generative model and domain scorer is the central design point. Fold 93 is used for selection and fold 74 is held out to check whether the gain is more than a selection effect.

## Where to go next

- **Code walkthrough** → `Code walkthroughs / Boltzmann machine generation`.
- **Runnable notebook** → `Quick start / Boltzmann machine generation`.
- **Upstream source** → [KPP on GitHub](https://github.com/qboson/kaiwu-pytorch-plugin).
