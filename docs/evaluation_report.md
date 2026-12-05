# Phase 8 Evaluation Report (Synthetic Simulation)

> **Synthetic simulation only.** These numbers measure behavior inside the synthetic student
> simulator and are **not** evidence of real-world educational effectiveness.

## Training Configuration
- Config: [configs/default.yaml](file:///d:/Workspace/Projects/AI-ML/EduAdapt-RL/configs/default.yaml)
- Episodes: `300`, `max_steps=30`, `gamma=0.99`, `lr=1e-3`, `batch_size=64`, `target_update_interval=200`
- Command: `.\.venv\Scripts\python.exe -m app.training --config configs/default.yaml --output-dir experiments/phase8_dqn`
- Observed training outcome: `best_eval_return=13.612`, `final_eval: return=13.612±4.566, mastery_gain=+0.401, success=72.1%, disengaged=6.7%`

## Multi-Seed Comparison (5 seeds × 30 episodes/seed)

### Standard Profiles (`beginner`, `intermediate`, `advanced`)
| Policy | Return | Mastery Gain | Success | In-Band | Disengaged | Entropy |
|---|---:|---:|---:|---:|---:|---:|
| `random` | `+3.75±0.72` | `+0.154±0.012` | `66.5±6.7%` | `22.0±2.6%` | `53.3±5.6%` | `1.61±0.00` |
| `fixed_very_easy` | `+1.98±0.83` | `+0.054±0.017` | `87.6±2.4%` | `42.0±8.8%` | `75.3±5.4%` | `0.00±0.00` |
| `fixed_medium` | `+1.83±0.85` | `+0.098±0.021` | `71.5±6.8%` | `23.1±3.6%` | `70.7±3.9%` | `0.00±0.00` |
| `fixed_very_hard` | `+0.45±1.70` | `+0.063±0.031` | `46.0±9.2%` | `33.1±8.7%` | `63.3±10.1%` | `0.00±0.00` |
| `rule_based` | `+10.04±0.86` | `+0.315±0.031` | `66.1±3.6%` | `56.9±3.8%` | `27.3±8.0%` | `1.39±0.07` |
| **`dqn` (300 ep)** | **`+11.48±0.79`** | **`+0.329±0.024`** | `71.6±2.9%` | **`64.5±2.4%`** | **`16.7±9.7%`** | `1.42±0.06` |

### Held-Out Profiles (`struggling_persistent`, `fast_impatient`, `moderate_variable`)
| Policy | Return | Mastery Gain | Success | In-Band | Disengaged | Entropy |
|---|---:|---:|---:|---:|---:|---:|
| `random` | `+5.69±0.72` | `+0.203±0.019` | `63.8±2.4%` | `24.0±1.1%` | `30.0±7.0%` | `1.61±0.00` |
| `fixed_very_easy` | `+2.34±0.19` | `+0.056±0.003` | `95.5±0.9%` | `38.5±3.1%` | `68.0±3.4%` | `0.00±0.00` |
| `fixed_medium` | `+4.10±1.35` | `+0.180±0.036` | `68.1±2.2%` | `23.0±5.3%` | `54.0±9.3%` | `0.00±0.00` |
| `fixed_very_hard` | `-4.20±0.50` | `-0.031±0.012` | `16.9±3.2%` | `3.0±4.3%` | `74.0±7.1%` | `0.00±0.00` |
| `rule_based` | `+12.24±0.69` | `+0.397±0.024` | `61.6±2.1%` | `57.7±2.1%` | `20.7±6.5%` | `1.34±0.04` |
| **`dqn` (300 ep)** | **`+12.41±0.60`** | `+0.382±0.025` | `67.2±1.0%` | **`64.5±1.3%`** | `21.3±4.5%` | `1.44±0.03` |

### Reward Ablation (`w_challenge=0.0`, Standard Profiles)
| Policy | Return | Mastery Gain |
|---|---:|---:|
| `random` | `+2.79±0.58` | `+0.154±0.012` |
| `fixed_very_easy` | `+0.78±0.53` | `+0.054±0.017` |
| `fixed_medium` | `+1.04±0.78` | `+0.098±0.021` |
| `fixed_very_hard` | `-0.85±1.26` | `+0.063±0.031` |
| `rule_based` | `+7.14±0.74` | `+0.315±0.031` |
| **`dqn` (300 ep)** | **`+7.98±0.61`** | **`+0.329±0.024`** |

## Key Takeaways
1. **Accuracy ≠ Learning:** `fixed_very_easy` achieves 87.6–95.5% accuracy but the lowest mastery gain (`+0.054`) and high boredom disengagement (`68–75%`).
2. **DQN learns adaptive difficulty:** Over 300 episodes, `dqn` outperforms all baselines on standard profiles (highest return `+11.48±0.79`, highest mastery gain `+0.329±0.024`, lowest disengagement `16.7%`, highest in-band challenge `64.5%`) and generalizes to held-out profiles (`+12.41±0.60`).
3. **Ablation stability:** Removing `w_challenge` preserves the policy ranking (`dqn > rule_based > random > fixed_*`).
