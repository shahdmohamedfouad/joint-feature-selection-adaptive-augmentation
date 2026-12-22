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
(small classes kept whole); validation and test sets are unchanged. The number
of seeds behind every number is printed in the tables below: WDBC and Diabetes
both have seed 42 for every arm, and the two-agent arms also have seed 43 on
WDBC. Nothing here is claimed as significant.

## Results

<!-- ABLATION -->

## Discussion

**WDBC cannot separate the arms.** Every configuration lands within 0.019 of
the others on test macro-F1, and the masked random policy reaches 0.9875 like
the trained ones: the dataset is small and easy enough that the first few steps
already find a feature set the Random Forest classifies almost perfectly, so
the policy has very little left to improve. The single exception is MAPPO at
0.9688, which equals its own baseline exactly. On WDBC the differences are
seed noise and the dataset says nothing about the methods.

**Diabetes separates the arms, and it separates them by a factor that has
nothing to do with the number of agents.** Against the baseline of the same
seed: MAPPO +0.0165, aug_only +0.0123, fs_only 0.0000, single 0.0000, and
independent PPO -0.0138 over its two seeds. The arms that beat the baseline are
exactly the arms whose augmentation agent actually augments: MAPPO emits 163
synthetic samples and aug_only 63, while fs_only and single emit none at all.
Independent PPO sits in between with 33 and does not gain.

**Which agent contributes more: the augmentation one.** fs_only, where only the
feature-selection agent learns, reproduces the baseline to four decimals on
diabetes (0.7057): with eight features and no augmentation the pipeline is the
plain Random Forest. aug_only, where only the augmentation agent learns, is the
one that gains (+0.0123). So on this dataset the feature-selection agent adds
nothing on its own and the augmentation decision is what carries the result.

**Two agents versus one.** The single joint-action agent reproduces the
baseline exactly (0.7057), the same as fs_only and no better than independent
PPO. Handing one policy the whole product action space does not help by itself.
What makes the two-agent split pay is the centralized critic: MAPPO is the only
configuration that both augments substantially and beats the baseline, which is
what CTDE is supposed to buy when the shared reward makes each agent's own
return a poor signal for its own contribution.

**Cost.** At 150 episodes per run the environment dominates: MAPPO 122-198 s,
PPO 126-186 s, single 137-138 s, fs_only 94-118 s, random 115 s. The extra
central critic costs nothing measurable next to retraining the Random Forest
and the SHAP explainer at every step, so centralized training is essentially
free at this scale, which is the practical argument for using it here.

**What this does not show.** With one or two seeds per cell none of these
differences is significant, and the ordering between MAPPO and aug_only
(+0.0165 vs +0.0123, one seed each) should not be read as a ranking. The
defensible statement is narrower and still useful: on the dataset that is not
saturated, the pipeline only beats the baseline when the augmentation agent
learns to act, and in this setup the centralized critic is what gets it there.

## Limitations

The seed count is the main one: every arm has seed 42, and only the two-agent
arms have a second seed on WDBC. No significance is claimed and none should be
read into any difference here; a paired Wilcoxon test needs far more seeds than
this. WDBC is saturated, so it says nothing about the methods. The row cap
changes the augmentation budget on large datasets, and Dry Bean and Credit Card
Fraud were not run in this pass. Finally, SHAP and LIME explain the Random
Forest the environment retrains, not the policy network itself.
