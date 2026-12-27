# Training and learning results

The agent has no neural training. It learns by updating the likelihood tables of a naive Bayes model from verified outcomes (and, optionally, an engineer's label), so its training results are learning curves and paired comparisons against a frozen copy of itself. All numbers are from `results/evaluation.json` (`python -m iso8583_agent.evaluate`), 5 streams of 1000 cases, windows of 100, bootstrap 95% intervals.

## Good outcome by window of 100 cases (mean of 5 streams)

Good outcome = resolved, or handed over with the right cause named.

### DEV world

| from case | frozen | learner | learner+memory | learner+feedback |
|---|---|---|---|---|
| 0 | 99.4% | 99.2% | 96.8% | 99.2% |
| 100 | 99.4% | 99.2% | 96.2% | 99.2% |
| 200 | 99.4% | 99.4% | 98.2% | 99.4% |
| 300 | 99.4% | 99.4% | 96.4% | 99.4% |
| 400 | 99.4% | 99.2% | 94.8% | 99.4% |
| 500 | 99.8% | 99.8% | 96.0% | 99.8% |
| 600 | 99.2% | 99.2% | 93.0% | 99.2% |
| 700 | 99.6% | 99.6% | 95.2% | 99.6% |
| 800 | 99.6% | 99.6% | 94.8% | 99.6% |
| 900 | 100.0% | 100.0% | 96.0% | 100.0% |

### TEST world

| from case | frozen | learner | learner+memory | learner+feedback |
|---|---|---|---|---|
| 0 | 93.0% | 92.8% | 92.8% | 93.4% |
| 100 | 93.8% | 92.0% | 92.6% | 91.6% |
| 200 | 93.8% | 92.2% | 89.6% | 92.0% |
| 300 | 91.8% | 90.4% | 88.4% | 92.0% |
| 400 | 93.2% | 92.4% | 91.0% | 93.4% |
| 500 | 92.6% | 90.4% | 87.0% | 91.4% |
| 600 | 92.8% | 90.4% | 89.2% | 91.8% |
| 700 | 90.8% | 88.0% | 87.8% | 92.0% |
| 800 | 92.6% | 89.8% | 88.6% | 93.0% |
| 900 | 92.0% | 90.8% | 89.4% | 93.6% |

## Does learning help? Paired difference to the frozen copy (TEST world)

| learner | good outcome | top-1 | resolution |
|---|---|---|---|
| learner | -1.7 [-2.2, -1.2] | -0.9 [-1.3, -0.5] | -0.5 [-1.3, +0.2] |
| learner+memory | -3.0 [-3.6, -2.4] | -2.2 [-2.9, -1.4] | -0.0 [-0.8, +0.8] |
| learner+feedback | -0.2 [-0.7, +0.3] | +1.2 [+0.6, +1.7] | +1.6 [+0.9, +2.3] |

## Drift (DEV becomes TEST at case 400 of 1000)

| from case | frozen | learner | learner+feedback |
|---|---|---|---|
| 0 | 99.8% | 99.0% | 99.0% |
| 100 | 99.4% | 98.2% | 98.2% |
| 200 | 99.4% | 98.4% | 98.4% |
| 300 | 99.4% | 98.2% | 98.8% |
| 400 | 89.4% | 89.2% | 86.6% |
| 500 | 95.0% | 95.6% | 94.2% |
| 600 | 93.8% | 93.0% | 93.0% |
| 700 | 93.6% | 92.8% | 93.6% |
| 800 | 93.0% | 92.4% | 93.6% |
| 900 | 93.0% | 92.4% | 94.6% |

## Final test-set results (TEST world, 600 cases, a human approves high-risk actions)

| system | top-1 | top-3 | good outcome |
|---|---|---|---|
| A | 65.3% [62.3, 68.3] | 85.9% [83.6, 88.2] | n/a |
| B | 80.6% [77.3, 83.5] | 95.8% [94.4, 97.3] | n/a |
| C | 90.5% [88.2, 92.7] | 97.5% [96.2, 98.6] | 93.7% [91.7, 95.5] |
| L | 90.7% [88.5, 92.8] | 97.7% [96.3, 98.8] | 93.2% [91.2, 95.0] |
| L+memory | 90.2% [87.8, 92.5] | 97.8% [96.7, 98.8] | 92.0% [89.7, 94.0] |
| L+feedback | 91.3% [89.0, 93.5] | 97.8% [96.7, 98.8] | 93.3% [91.2, 95.2] |

A = response-code lookup, B = rules only, C = full agent without learning, L = learning agent, L+memory adds case memory, L+feedback adds engineer labels.

Charts: `results/figures/20_learning_curves.png`, `19_learning_effect.png`, `21_drift.png`, `13_baselines.png`. Full tables: `results/REPORT.md`.
