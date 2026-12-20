# Execution Scripts (`scripts/`)

Run all commands from the **project root** directory (`joint-feature-selection-adaptive-augmentation`).

## DQN Training & Evaluation

- **Fast smoke test** (light mode, 20 episodes on `wdbc`):
  ```bash
  python -m scripts.train_dqn --light --episodes 20 --datasets wdbc --seeds 42
  ```

- **Full-mode DQN training** (both `wdbc` and `diabetes`, seeds `42 43 44`, 300 episodes):
  ```bash
  python -m scripts.train_dqn --episodes 300 --datasets wdbc diabetes --seeds 42 43 44
  ```

- **Random masked baseline** (sanity floor with the same loop and budgets):
  ```bash
  python -m scripts.train_dqn --random --episodes 300 --out results/random_dqn
  ```

- **Evaluate trained DQN checkpoints on held-out test sets**:
  ```bash
  python -m scripts.evaluate_dqn --in results/dqn --random-dir results/dqn_random --vanilla-dir results/dqn_vanilla
  ```

- **Summarize training curves, diagnostics, ablations & report figures**:
  ```bash
  python -m scripts.summarize_dqn --in results/dqn --random-dir results/dqn_random --vanilla-dir results/dqn_vanilla
  ```

- **Useful DQN options**:
  - `--vanilla-dqn`: disable Double DQN (standard single-estimator target max, used for ablation)
  - `--lr 5e-4`, `--batch-size 64`, `--buffer-size 10000`, `--target-update 100`
  - `--eps-start 1.0 --eps-end 0.05 --eps-decay 1200`
  - `--no-xai`: zero XAI state blocks (ablation)
  - `--out results/dqn`: output directory for checkpoints, curves, logs, and CSVs

## PPO Training & Evaluation

- **Fast smoke test**:
  ```bash
  python -m scripts.train_ppo --light --episodes 20 --datasets wdbc --seeds 42
  ```

- **Full-mode PPO training**:
  ```bash
  python -m scripts.train_ppo --episodes 300 --datasets wdbc diabetes --seeds 42 43 44
  ```

## Outputs Written Per Run

Under `--out` (e.g., `results/dqn/` or `results/ppo/`):
- `episodes_<run_id>.csv`: per-episode rewards, lengths, validation F1, selected features, synthetic counts, and timing
- `curve_<run_id>.png`: cumulative shared reward and best validation Macro-F1 learning curves
- `checkpoints/<run_id>/`: `feature_agent.pt/.json` and `augmentation_agent.pt/.json`
- `update_log_<run_id>.json`: per-update training diagnostics (loss, Q-values, TD-error, epsilon for DQN; policy/value loss, entropy, KL for PPO)
- `logs/<run_id>.jsonl`: per-transition JSON Lines log (decisions, reward, info)
- `final_results.csv`: greedy-policy validation and held-out test metrics alongside the no-augmentation baseline

## Recovery & Statistical Comparison

- **Rebuild `final_results.csv` from finished PPO/random checkpoints**:
  ```bash
  python -m scripts.resume_results --out results/ppo
  ```

- **Compare PPO results vs. Random and Baseline (Wilcoxon signed-rank test)**:
  ```bash
  python compare_results.py --ppo results/ppo_10/final_results.csv --out comparison.txt
  ```

## Other Scripts

- `python scripts/run_xai_demo.py --dataset wdbc`: XAI (SHAP + LIME + decision log) demonstration
- `python -m pytest tests/test_dqn.py -v`: DQN unit and integration tests
- `python -m pytest tests/ -q`: full test suite
