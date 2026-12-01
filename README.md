# LLM Priors for Contextual Bandits

Code and results for **"LLM Priors for Contextual Bandits: A NeuralBandit Reproduction and an LLM + LinUCB Extension"** (COMS W4726 final project, Columbia University).

Mutian Li (ml5308@columbia.edu), Chenchen Ma (cm4671@columbia.edu)

The project has two parts:

1. **Reproduction** of NeuralBandit (Allesiardo, Féraud and Bouneffouf, ICONIP 2014) on the UCI Forest Covertype dataset: NB1, NB2, NB3 and the baselines Banditron, LinUCB and CTS, in stationary and drifting settings, 2.5 million rounds × 10 seeds.
2. **Extension**: LLM + LinUCB on AG News. A frozen Qwen2.5-0.5B-Instruct model scores each topic, and LinUCB learns a residual correction on top of those scores with an uncertainty bonus.

## Repository layout

```
.
├── README.md
├── requirements.txt
├── reproduction/                       # Part 1: NeuralBandit reproduction
│   ├── neuralbandit_gcp.py             #   NB1, NB2, NB3 and Random (main neural runs)
│   ├── neuralbandit_baselines.py       #   Banditron, LinUCB, CTS
│   ├── neuralbandit_diagnostics.py     #   saturation / gradient diagnostics (Section 3.3)
│   ├── plot_reproduction.py            #   Table 2, Figures 1 and 2
│   ├── checkpoints/                    
│   ├── baseline_checkpoints/
│   ├── diagnostic_checkpoints/
│   ├── logs/
│   └── reproduction_figures/
└── extension/                          # Part 2: LLM + LinUCB on AG News
    ├── 01_ag_news_llm_scoring.py       #   Colab export for scoring and evaluation
    ├── ag_news_qwen25_05b_*.csv        #   Cached Qwen scores
    ├── ag_news_disjoint_3000_*.csv     #   Article order, scores, rewards, and summary
    ├── ag_news_fresh_1000_*.csv        #   Held-out rewards and summary
    ├── ag_news_*_five_shuffles_*.csv   #   Results across five article orders
    └── ag_news_7600_cumulative_accuracy.pdf
```

## Setup

Python 3.10 or newer.

```bash
pip install -r requirements.txt
```

The Covertype part runs on CPU only. The AG News scoring step needs a GPU (we used Google Colab); everything after scoring runs on CPU from the cached scores.

## Part 1: Reproducing the Covertype results

The scripts download Covertype through scikit-learn's `fetch_covtype`. Run them from `covertype_reproduction/`:

```bash
# main neural runs (NB1, NB2, NB3, Random)
ROUNDS=2500000 SEED_COUNT=10 WORKERS=32 python neuralbandit_gcp.py

# conventional baselines (Banditron, LinUCB, CTS)
ROUNDS=2500000 SEED_COUNT=10 python neuralbandit_baselines.py

# diagnostics (kept separate from the main comparison)
ROUNDS=100000 SEED_COUNT=3 python neuralbandit_diagnostics.py

# tables and figures
python plot_reproduction.py
```

On Windows PowerShell, set the variables first, for example `$env:ROUNDS=2500000`.

- `WORKERS` sets the number of parallel processes. We ran the neural experiments on a 32-vCPU and the baselines and diagnostics on a 64-vCPU Google Cloud machine; the full runs take many hours on a laptop.
- Runs are checkpointed per seed, so an interrupted run resumes where it stopped.
- The scripts write to a folder named after a hash of the configuration (for example `checkpoints/323ed073f9a3a0f1/`):

| Folder in this repository | Contents |
|---|---|
| `checkpoints/323ed073f9a3a0f1` | 2.5M rounds, seeds 42-51 |
| `checkpoints/314d7a5babdff568` | 10k rounds, seeds 42-45 |
| `baseline_checkpoints/0acf678e0f053221` | 2.5M rounds, seeds 42-51 |
| `baseline_checkpoints/50833a1c8e331058` | 10k rounds, seed 42 |
| `diagnostic_checkpoints/d88f70c52175e8d0` | 100k rounds, seeds 42-44 |

### Main settings

| Parameter | Value |
|---|---|
| Rounds per run | 2,500,000 (drift: classes rotate every 500,000 rounds) |
| Seeds | 42-51 |
| Committee (NB2, NB3) | hidden width {1, 5, 25, 50, 100} × learning rate {0.01, 0.1, 1} |
| NB1 | width 25, learning rate 0.1 |
| Action / EXP3 exploration | 0.005 / 0.1 |
| LinUCB α / CTS scale / Banditron exploration | 1 / 1 / 0.1 |

### Results (accuracy %, mean over 10 seeds; late = last 100,000 rounds)

| Method | Stationary overall | Stationary late | Published late | Drift overall | Drift late |
|---|---|---|---|---|---|
| Random | 14.27 | 14.27 | — | 14.29 | 14.33 |
| NB1 | 42.47 | 42.50 | — | 13.85 | 1.12 |
| NB2 | 61.43 | 63.57 | 76 | 52.76 | 55.95 |
| NB3 | 40.03 | 39.98 | 73 | 13.31 | 1.81 |
| Banditron | 55.99 | 56.33 | 57 | 55.07 | 55.79 |
| CTS | 71.43 | 71.87 | 73 | 42.35 | 65.84 |
| LinUCB | 71.90 | 72.04 | 72 | 45.76 | 55.80 |

The conventional baselines match the published values closely; NB2 and NB3 do not. See Section 3 of the paper for the diagnostics and the implementation choices that the original paper leaves unspecified.

## Part 2: LLM + LinUCB on AG News

This extension uses Qwen2.5-0.5B-Instruct to score the four AG News topics. LinUCB learns a correction to those scores from bandit feedback and adds an exploration bonus.

### Running the experiments

[01_ag_news_llm_scoring.py](extension/01_ag_news_llm_scoring.py) was exported from a Google Colab notebook. Run the relevant sections cell by cell in Colab. Mount Google Drive and set `project_dir` to your project folder. The first section uses `project_dir / "llm_scores"` for its CSVs. If you use the cached scores, copy them from `extension/` into that Drive folder and point the later `score_dir` and `results_dir` assignments there as well.

The script covers:

1. Qwen scoring with an initial A–D prompt and the final Yes/No prompt, which asks one question per topic. The initial prompt always returned “A” in the pilot.
2. A 100-article development pilot comparing LLM-only, LinUCB, LLM + LinUCB, and an AG News adaptation of NB2, with experiments varying the correction weight and exploration bonus.
3. A 1,000-article held-out evaluation across five article orders, excluding the pilot articles.
4. A separate 3,000-article evaluation that excludes both the pilot and the original held-out sample. See the [3,000-article summary](extension/ag_news_disjoint_3000_summary.csv).
5. A full evaluation on all 7,600 test articles across five article orders.

To rerun the full-test comparison on CPU, use the [cached scores for all 7,600 articles](extension/ag_news_qwen25_05b_yesno_test_full_n7600.csv) and start at the full-test evaluation section.

The full-test comparison uses 128-dimensional L2-normalized hashed text features plus an intercept, exploration α = 0.5, and correction weight w = 0.5. The article-order seeds are 101–105, and the bandit seed is 42.

### Results on the full AG News test split

The overall and final-window accuracies are means across five article orders. The range shows the minimum and maximum overall accuracy across those orders.

| Method | Overall accuracy (%) | Range (%) | Last 1,000 rounds (%) |
|---|---:|---:|---:|
| LLM-only | 82.5 | 82.5–82.5 | 82.4 |
| LinUCB | 51.7 | 51.2–52.2 | 54.8 |
| LLM + LinUCB | 73.8 | 73.3–74.1 | 75.7 |
| NB2 | 24.7 | 24.4–25.0 | 23.9 |

LLM-only achieved the highest overall accuracy. Adding the LLM scores to LinUCB raised overall accuracy from 51.7% to 73.8%.

[Summary CSV](extension/ag_news_7600_five_shuffles_summary.csv) · [Per-round rewards](extension/ag_news_7600_five_shuffles_round_rewards.csv) · [Cumulative accuracy plot](extension/ag_news_7600_cumulative_accuracy.pdf)


## References

- R. Allesiardo, R. Féraud, D. Bouneffouf. A Neural Networks Committee for the Contextual Bandit Problem. ICONIP 2014. [arXiv:1409.8191](https://arxiv.org/abs/1409.8191)
- Covertype dataset: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/31/covertype)
- AG News dataset: [fancyzhx/ag_news](https://huggingface.co/datasets/fancyzhx/ag_news)
- Qwen2.5-0.5B-Instruct: [model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
