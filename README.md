# Do high frequencies dissipate first? Code for the report

Code and results for the mini-project report *Do High Frequencies Dissipate First? Rechecking
the Evidence in FIDE and Comparing Various Ways to Match the Dissipation* (430.758 (002)
Topics in Signal Processing, Generative Diffusion Models).

The report rechecks one observation of FIDE (Galib, Tan and Luo, NeurIPS 2024) and then
compares several ways of adding noise.

| Folder | Report | What it does | Needs |
|---|---|---|---|
| `Q1/` | Section 2, Figure 1 | forward process only, no training | numpy, matplotlib |
| `Q2/` | Sections 3 and 4, Tables 1 and 2 | trains 9 models with 5 seeds and evaluates them | PyTorch, a GPU for the training |

A Korean version of this file is in `README.ko.md`.

## Setup

```
pip install -r requirements.txt
```

Every command below is run inside the folder of its script (`Q1/` or `Q2/`).

| Used for | Python | numpy | matplotlib | PyTorch |
|---|---|---|---|---|
| everything except the training (on a CPU) | 3.14.5 | 2.5.5 | 3.11.2 | 2.16.0 (CPU) |
| the training and the generation (one RTX 4090) | | | | 2.5.1+cu124 |

## One command per figure and table

These three items read result files that are stored in this repository. They need no GPU
and finish in a few seconds.

| Report item | Command | Output |
|---|---|---|
| Figure 1 | `cd Q1` then `python report_figures.py` | `Q1/figures/report_fig_residual_and_snr.pdf` |
| Table 1 | `cd Q2` then `python tables.py --setting w30n100` | `Q2/results/table_paper_w30n100.tex` |
| Table 2 | the same command | `Q2/results/table_metrics_w30n100.tex` |

The two `.tex` files are the tables of the report as they are, read with `\input`.

## Q1 from the start

No random number is drawn outside the seeds listed below, so every run gives the same
numbers. Each script writes `results/<name>.json`, `results/<name>.npz` and a figure in
`figures/`. All of them together take under a minute on a CPU.

| Step | Command | What the report takes from it |
|---|---|---|
| 0 | `python check_setup.py` | checks of the shared code, no number of the report |
| 1 | `python exp1_1_single_run.py` | six single runs. The block maximum is above the median in 24% to 92% of the first 120 steps, and inflation changes this at most from 24% to 35% |
| 2 | `python exp1_2_mean_vs_median.py` | 10,000 runs. The ratio 1.18, the window minimum, the median of 0.41 at step 200, and the left panel of Figure 1 |
| 3 | `python exp1_3_many_runs.py` | 1,000 runs. The 52% with and without inflation |
| 4 | `python exp1_4_spike_vs_bump.py` | a spike and a bump with the same peak have the same residual |
| 5 | `python exp1_5_formula.py` | the residual formula reproduces the curves within 1.5% |
| 6 | `python exp1_6_band_snr.py` | band SNR. Steps 169 and 351, noise levels 0.26 and 0.72, power 0.35 and 2.53, steps 184, 292 and 373 with inflation, and the other two panels of Figure 1 |
| 7 | `python report_figures.py` | Figure 1, from the results of steps 2 and 6 |

## Q2 from the start

Every command takes `--setting w30n100` (window length 30, 100 steps, the setting of the
released FIDE code). Without it the scripts use another setting that the report does not
use.

| Step | Command | Time | What it gives |
|---|---|---|---|
| 1 | `python check_methods.py --setting w30n100` | 1 s | the steps at which each band falls below an SNR of 1 (Section 3) |
| 2 | `python check_sampler.py --setting w30n100` | 20 s | the reverse process with the best possible denoiser, no training |
| 3 | `python smoke_test.py --quick --setting w30n100` | 70 s on a CPU | a few updates of every method, to see that training and generation run |
| 4 | `python run_sweep.py --workers 1 --setting w30n100 --seeds 0,1,2,3,4 --n 20000 --sample-batch 20000` | 4.5 hours on one RTX 4090 | 45 runs (9 methods, 5 seeds). Each run trains for 20,000 updates and generates 20,000 windows |
| 5 | `python evaluate.py --setting w30n100` | 1 min on a CPU | `results/metrics_w30n100.json` and `.csv` |
| 6 | `python paper_metrics.py --setting w30n100` | 3 s | `results/paper_metrics_w30n100.json` |
| 7 | `python tables.py --setting w30n100` | 1 s | Tables 1 and 2, and the numbers that the text of Section 4 quotes |

Step 4 is the only step that needs a GPU, and it does not have to be repeated. For each of
the 45 runs of the report this repository keeps, under
`Q2/runs/ar1_w30n100/<method>/seed<k>/`,

| File | Content |
|---|---|
| `stats_20000.npz` | summary of the 20,000 windows generated after 20,000 updates (block maxima, largest change in one step, power of each bin, quantiles of all values, the first 2,000 windows) |
| `train_log.json` | configuration of the run and the training loss |
| `sample_log_20000.json` | configuration of the generation |
| `done.json` | mark of a finished run |

so steps 5 to 7 recompute every number of Tables 1 and 2 on a CPU. The trained models
(`model_*.pt`) are not stored. The sweep also saves models after 800 and 4,000 updates. The
report uses only the last update, and only its statistics are kept here.

## Seeds

| What | Seed |
|---|---|
| AR(1) series of Q1 and Q2 | 0 (`DATA_SEED`) |
| Q1, single runs | seeds 0 to 5. Seed s uses window s and noise seed 1000 + s |
| Q1, experiments 1-2 and 1-5 | noise seed 2 |
| Q1, experiment 1-3 | noise seed 3 |
| Q1, experiment 1-4 | noise seeds 4 (spike) and 5 (bump) |
| Q2, training | 0, 1, 2, 3, 4. The seed sets the initial network, the batches and the noise |
| Q2, generation | 10000 + training seed |
| Q2, windows of the true process used as the truth | 12345 (`TRUTH_SEED`) |

## Configuration of the reported numbers

| | Q1 | Q2 |
|---|---|---|
| Data | synthetic AR(1), x_t = 0.5 x_{t-1} + e_t, e_t ~ N(0, 0.05^2), standardized | the same process, 20,000 training windows |
| Window length | 50 | 30 |
| Steps | the first 200 of 1000 | 100 |
| Schedule | beta linear from 1e-4 to 0.02 | beta linear from 1e-4 to 0.2 |
| rFFT bins | 26, the 5 highest are inflated | 16, the 3 highest are inflated |
| Bands | low 0-4, middle 5-20, high 21-25 | low 0-2, middle 3-12, high 13-15 |
| Inflation weights | 1.1, 2, 3 | 1.1, 2, 3 |
| Network | none | the Transformer of the released FIDE code without the block-maximum input, hidden size 64, 8 attention layers with one head, 145,793 parameters |
| Training | none | Adam, learning rate 1e-3, batch size 2,000, 20,000 updates, mean squared error |
| Generation | none | 100 reverse steps with the variance of the forward step, 20,000 windows per model |

The values are set in `Q1/q1_common.py` and `Q2/q2_common.py`, and each
`train_log.json` records them for its run. `Q2/model.py` follows `Code/model.py` of
github.com/galib19/FIDE.

## Names in the code and in the report

| Code | Report |
|---|---|
| `M0` | M0, plain DDPM |
| `M1_g1.1`, `M1_g2`, `M1_g3` | M1 with gamma = 1.1, 2, 3 |
| `M2_g1.1`, `M2_g2`, `M2_g3` | M2. It is not trained. It is the output of M1 with the three highest bins divided by gamma |
| `M3` | M3 |
| `M3w` | M3, 2nd version |
| `M4`, `M5`, `M6` | M4, M5, M6 |

## Where the numbers in the text come from

| Text | Source |
|---|---|
| Section 2 | the Q1 table above, and the `.json` files in `Q1/results/` |
| Section 3, steps 35.5, 24.2, 17.7, 19.2, 29.8, 37.7 and 26.4 | step 1 of Q2, `Q2/results/check_methods_w30n100.json` |
| Section 4, 0.86 to 1.19 times the printed values | printed by step 7 of Q2 |
| Section 4, the bin with the largest error in each seed | printed by step 7 of Q2 |
| Section 4, all other numbers | Tables 1 and 2 |

## What was checked

From a fresh copy of this repository, every command above except step 4 of Q2 was run on a
CPU. The Q1 results and the two check results came out equal to the stored files, the image
of Figure 1 came out equal (its PDF differs only in the creation date), and the two tables
came out equal to the tables of the report. The training itself (step 4) was not repeated. Whether another GPU or another PyTorch version gives the same trained models was
not tested.
