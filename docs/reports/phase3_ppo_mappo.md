# PPO and MAPPO

## Method

**PPO (independent).** Each agent has its own actor-critic, rollout buffer and
clipped-objective update. Both receive the same shared reward.

**MAPPO.** Centralized training, decentralized execution. Each agent's actor
(2 x 64, tanh) sees only its own observation. One critic (2 x 128) sees both
observations concatenated. GAE (gamma 0.99, lambda 0.95) is computed once from
the central value and the shared reward; the normalised advantage updates both
actors with the clipped objective (epsilon 0.2) and an entropy bonus. Invalid
actions are masked in acting and in updating.

**Ablation.** *single*: one PPO agent over the joint action space (same
observations and actions as the two-agent system). *fs_only* / *aug_only*: one
agent learns while the other does nothing. *random*: masked random policy.

## Protocol

Datasets: WDBC and Pima Diabetes, the same two datasets as Phase 2, so the
Phase 3 numbers sit directly next to the Phase 2 ones. Dry Bean and Credit Card
Fraud were prepared but not run in this pass: the environment retrains a Random
Forest and a SHAP explainer at every step, which makes one run CPU-bound, and
the run budget went to the two datasets the Phase 2 comparison uses.

No hyper-parameter tuning. The default PPO settings of Phase 2 are used
unchanged (lr 3e-4, 128 rollout steps, clip 0.2, entropy 0.01, GAE gamma 0.99 /
lambda 0.95, 10 update epochs); the ablation arms reuse the PPO settings, so
every arm differs only in how the decisions are split between agents.

Each run trains for 150 episodes, then the greedy policy is evaluated once on
the held-out test split next to the no-augmentation Random Forest baseline on
the same split. Training rows are capped at 10,000 by stratified subsampling
(small classes kept whole); validation and test sets are unchanged. The seed
count behind every number is printed in the tables: on diabetes MAPPO has five
seeds (42-46) and independent PPO three (42-44), while single, fs_only and
aug_only still have seed 42 only. Each seed draws its own train/validation/test
split, so a run is only compared with the arms that share its seed, and every
difference quoted below is a paired difference on a shared seed.

## Results

Mode: full. Episodes: [150].

### diabetes

| algorithm | n_seeds | test_macro_f1 | test_balanced_accuracy | test_g_mean | test_auc_pr | selected_features | synthetic_samples |
|---|---|---|---|---|---|---|---|
| aug_only | 1 | 0.7181 ± 0.0000 | 0.7083 ± 0.0000 | 0.6872 ± 0.0000 | 0.7211 ± 0.0000 | 8.0000 ± 0.0000 | 63.0000 ± 0.0000 |
| fs_only | 1 | 0.7057 ± 0.0000 | 0.6961 ± 0.0000 | 0.6714 ± 0.0000 | 0.7177 ± 0.0000 | 8.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| mappo | 5 | 0.7229 ± 0.0575 | 0.7193 ± 0.0535 | 0.7112 ± 0.0526 | 0.7123 ± 0.0750 | 7.6000 ± 0.5477 | 111.4000 ± 57.9940 |
| ppo | 3 | 0.6917 ± 0.0156 | 0.6846 ± 0.0137 | 0.6645 ± 0.0119 | 0.6842 ± 0.0589 | 7.6667 ± 0.5774 | 25.0000 ± 35.7911 |
| single | 1 | 0.7057 ± 0.0000 | 0.6961 ± 0.0000 | 0.6714 ± 0.0000 | 0.7177 ± 0.0000 | 8.0000 ± 0.0000 | 0.0000 ± 0.0000 |

![diabetes](ablation_diabetes.png)

### wdbc

| algorithm | n_seeds | test_macro_f1 | test_balanced_accuracy | test_g_mean | test_auc_pr | selected_features | synthetic_samples |
|---|---|---|---|---|---|---|---|
| aug_only | 1 | 0.9875 ± 0.0000 | 0.9844 ± 0.0000 | 0.9843 ± 0.0000 | 1.0000 ± 0.0000 | 30.0000 ± 0.0000 | 22.0000 ± 0.0000 |
| fs_only | 1 | 0.9875 ± 0.0000 | 0.9844 ± 0.0000 | 0.9843 ± 0.0000 | 0.9973 ± 0.0000 | 29.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| mappo | 2 | 0.9688 ± 0.0084 | 0.9673 ± 0.0020 | 0.9670 ± 0.0017 | 0.9964 ± 0.0026 | 29.5000 ± 0.7071 | 0.0000 ± 0.0000 |
| ppo | 2 | 0.9813 ± 0.0087 | 0.9797 ± 0.0065 | 0.9797 ± 0.0065 | 0.9977 ± 0.0033 | 29.5000 ± 0.7071 | 32.5000 ± 16.2635 |
| random | 1 | 0.9875 ± 0.0000 | 0.9844 ± 0.0000 | 0.9843 ± 0.0000 | 0.9982 ± 0.0000 | 24.0000 ± 0.0000 | 97.0000 ± 0.0000 |
| single | 1 | 0.9875 ± 0.0000 | 0.9844 ± 0.0000 | 0.9843 ± 0.0000 | 0.9965 ± 0.0000 | 30.0000 ± 0.0000 | 12.0000 ± 0.0000 |

![wdbc](ablation_wdbc.png)

### Paired differences (test Macro-F1, per seed)

| dataset | comparison | mean_diff | seeds | wins | ties | losses |
|---|---|---|---|---|---|---|
| diabetes | mappo - aug_only | 0.0041 | 1 | 1 | 0 | 0 |
| diabetes | mappo - fs_only | 0.0165 | 1 | 1 | 0 | 0 |
| diabetes | mappo - ppo | 0.0008 | 3 | 2 | 0 | 1 |
| diabetes | mappo - single | 0.0165 | 1 | 1 | 0 | 0 |
| diabetes | ppo - aug_only | -0.0123 | 1 | 0 | 0 | 1 |
| diabetes | ppo - fs_only | 0.0000 | 1 | 0 | 1 | 0 |
| diabetes | ppo - single | 0.0000 | 1 | 0 | 1 | 0 |
| wdbc | mappo - aug_only | -0.0127 | 1 | 0 | 0 | 1 |
| wdbc | mappo - fs_only | -0.0127 | 1 | 0 | 0 | 1 |
| wdbc | mappo - ppo | -0.0125 | 2 | 0 | 0 | 2 |
| wdbc | mappo - random | -0.0127 | 1 | 0 | 0 | 1 |
| wdbc | mappo - single | -0.0127 | 1 | 0 | 0 | 1 |
| wdbc | ppo - aug_only | 0.0000 | 1 | 0 | 1 | 0 |
| wdbc | ppo - fs_only | 0.0000 | 1 | 0 | 1 | 0 |
| wdbc | ppo - random | 0.0000 | 1 | 0 | 1 | 0 |
| wdbc | ppo - single | 0.0000 | 1 | 0 | 1 | 0 |

With 3 seeds a two-sided Wilcoxon test cannot go below p = 0.25, so no significance is claimed.

## Discussion

**WDBC cannot separate the arms.** Every configuration lands within 0.019 of
the others on test macro-F1, and the masked random policy reaches 0.9875 like
the trained ones: the dataset is small and easy enough that the first few steps
already find a feature set the Random Forest classifies almost perfectly, so
the policy has very little left to improve. On WDBC the differences are seed
noise and the dataset says nothing about the methods.

**Diabetes: the spread across seeds is larger than any difference between
arms.** MAPPO averages 0.7229 over five seeds with a standard deviation of
0.0575, but the baseline it is measured against is not a fixed number: because
each seed draws its own split, the plain Random Forest scores between 0.6627
and 0.7765 depending on the seed. Compared with its own baseline on the same
split, MAPPO gives +0.0165, +0.0028, -0.0322, -0.0245 and +0.0507 - a mean of
+0.0027 with a spread of 0.033, which is indistinguishable from zero. The sign
of the gain changes from seed to seed, so the single-seed picture from an
earlier pass (+0.0165 on seed 42) does not survive the extra seeds.

**Two agents versus one.** Independent PPO over three seeds gives 0.0000,
-0.0276 and +0.0122 against its own baseline (mean -0.0051); paired on the
three seeds the two arms share, MAPPO is +0.0008 ahead with two wins and one
loss. The single joint-action agent and fs_only reproduce the baseline exactly
on seed 42 (0.7057), and aug_only is +0.0123 on the same seed. None of these
gaps is larger than the seed-to-seed spread.

**What the augmentation agent does is visible; what it buys is not.** MAPPO's
augmentation agent acts far more than PPO's - 111 synthetic samples per run on
average against 25 - and MAPPO is the only arm that beats its own baseline in
more than one seed. That is a description of behaviour, not of performance: the
size of the resulting gain still changes sign across seeds.

**Cost.** At 150 episodes per run the environment dominates: MAPPO 122-198 s,
PPO 126-213 s, single 137-138 s, fs_only 94-118 s. The extra central critic
costs nothing measurable next to retraining the Random Forest and the SHAP
explainer at every step, so centralized training is essentially free at this
scale, which is the practical argument for using it here.

**The defensible statement.** On the saturated dataset nothing can be claimed.
On diabetes, at this scale, no configuration reliably beats the plain Random
Forest, and the two-agent split does not separate from a single PPO agent. The
dominant source of variance is the split itself, not the policy. Claiming a
method win from these numbers would be over-reading them; what the experiment
does establish is the pipeline, the ablation, and the size of the noise floor
that any future claim has to clear.

## Limitations

The seed count is still the main one, and it is uneven: five seeds for MAPPO,
three for PPO, one for each of the other three arms, so the single-seed arms
cannot be ranked against anything. Each seed draws its own split, which is why
the baseline moves by more than 0.1 across seeds and why only shared seeds can
be compared. A paired Wilcoxon test over five seeds cannot reach p < 0.05, so
no significance is claimed anywhere. WDBC is saturated and says nothing about
the methods. The row cap changes the augmentation budget on large datasets, and
Dry Bean and Credit Card Fraud were not run in this pass. Finally, SHAP and
LIME explain the Random Forest the environment retrains, not the policy network
itself.
