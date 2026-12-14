# Does Augmentation Make Test-Time Adaptation Safer?

CMPE 252: Artificial Intelligence, San José State University, Fall 2026

**Team:** Kirtan Patel and Yash Patel

> Status: project is done. All 6 models are trained and tested, all experiments (E1 to E6) are finished, and the final report is in [report/final_report.pdf](report/final_report.pdf) (LaTeX source in [report/main.tex](report/main.tex)).

## What is this project?

Image models are very good on clean pictures. But they make a lot more mistakes when pictures are blurry, noisy or foggy.

There is two ways to help:

1. **Train better.** Show the model edited pictures while training (CutMix, AugMix).
2. **Adjust while testing.** Let the model update itself a little bit on the new pictures (BN-adapt, Tent).

Adjusting while testing can go wrong sometimes. For example, it can fail when the pictures keep changing or when they come in small groups.

**Our question:** if a model was trained with edited pictures, is it safer to adjust it while testing?

## What we did

1. Trained a ResNet-18 in 4 ways: Standard, CutMix, AugMix with JSD, and AugMix without JSD. Total 6 models (2 seeds for Standard and AugMix + JSD).
2. Tested every model with no adaptation, BN-adapt and Tent on CIFAR-10-C (15 kinds of damage, 5 levels each, so 75 conditions).
3. Tested in 3 ways: the normal episodic test, a continual stream where damage keep changing, and small batches of 16.
4. Measured error, harm rate (how often adapting makes it worse), collapse and calibration (ECE).
5. Extra test (E6): reset Tent every few batches in the continual stream.

## Main results

Mean error over the 75 CIFAR-10-C conditions (episodic test, batch 200). Standard and AugMix + JSD are mean of 2 seeds.

| Model | Clean error | No adaptation | BN-adapt | Tent |
|---|---|---|---|---|
| Standard | 4.98% | 25.88% | 15.85% | 13.43% |
| CutMix | 3.82% | 28.50% | 15.33% | 12.22% |
| AugMix without JSD | 4.69% | 13.19% | 11.95% | 10.19% |
| AugMix + JSD | 4.76% | 11.01% | 10.45% | 9.01% |

What we found, in short:

- **AugMix + JSD has the lowest error** in every test, and the JSD loss helps by about 2 points.
- **But adapting hurts AugMix models more often.** BN-adapt makes 49–63% of conditions worse for AugMix, but only 19–25% for Standard and CutMix. The harm is small though, mostly on clean pictures and light damage.
- **Continual Tent is unstable on Standard and CutMix** (up to 16.2 points worse than no adaptation on one condition), but it stays stable on AugMix + JSD.
- **Resetting Tent every 100 batches fixes it.** Standard seed 2 goes from 25.97% to 18.55% and CutMix from 24.18% to 17.53%.

So the answer is: it depends what "safer" mean. Augmentation gives lower error and fewer big failures, but more small ones.

## Data

- **CIFAR-10:** 60,000 small pictures in 10 classes. Used for training.
- **CIFAR-10-C:** the CIFAR-10 test pictures with 15 kinds of damage. Used only for testing, never for training.

Both are free and public. AugMix here never use brightness, contrast, color or sharpness edits, because those are also in CIFAR-10-C and the test would not be fair.

## Repository layout

```
model.py            ResNet-18 for 32x32 images (takes images in [0, 1])
augmix.py           AugMix edits (no brightness/contrast/color/sharpness) and JSD loss
train.py            Train one model: standard, cutmix, augmix, or augmix_nojsd
time_epochs.py      Time 2 epochs of each method -> results/epoch_timing.csv
test_ops.py         Tests for the AugMix edits and the JSD loss
colab_train.ipynb   Train one model on Colab (set METHOD and SEED)
kaggle_train.ipynb  Train one model on Kaggle (set METHOD and SEED)

tta/data.py         CIFAR-10 / CIFAR-10-C loading
tta/models.py       ResNet-18 loader and RobustBench models
tta/methods.py      none / BN-adapt / Tent (Tent adapted from DequanWang/tent, MIT)
tta/streams.py      episodic, continual and small-batch tests
tta/metrics.py      error, ECE, paired bootstrap (harm rate), collapse score
eval.py             one model x one method x one test, saves all predictions
analyze.py          all metrics, maps and plots from the saved predictions (CPU)
tests/              tests for Stage 2

scripts/run_stage2.sh       all Stage 2 runs for some models, then analyze
scripts/run_e6.sh           E6 runs (Tent with a reset)
scripts/seed_summary.py     seed means and severity curves
scripts/rq3_table.py        RQ3 table
scripts/harm_maps_figure.py help/harm maps figure
notebooks/                  Stage 2 and E6 notebooks for Colab and Kaggle

results/all_models/  tables, figures and logs for all 6 models
results/e6/          E6 results
results/e1_colab/    E1 check on public RobustBench models
docs/                reports
```

## How to run it

Install:

```bash
pip install -r requirements.txt
```

Quick checks on a laptop (no GPU or download needed):

```bash
python -m pytest -q
python scripts/smoke_test.py
```

**Stage 1: train the models** (we used free T4 GPUs on Colab and Kaggle):

```bash
python train.py --method standard --seed 1
python train.py --method standard --seed 2
python train.py --method augmix --seed 1
python train.py --method augmix --seed 2
python train.py --method augmix_nojsd --seed 1
python train.py --method cutmix --seed 1
```

If training stop, just run the same command again. It continue from `runs/<method>_seed<N>/last.pt`. Colab and Kaggle steps are in [docs/member1_training.md](docs/member1_training.md).

**Stage 2: test the models:**

```bash
CIFAR10C_HF_REPO=YashP54/cifar10-c bash scripts/download_cifar10c.sh
OUT=results bash scripts/run_stage2.sh runs/*/final.pt
OUT=results bash scripts/run_e6.sh runs/standard_seed2/final.pt runs/cutmix_seed1/final.pt
python scripts/seed_summary.py
python scripts/rq3_table.py
python scripts/harm_maps_figure.py
```

The Stage 1 models (`runs/<method>_seed<N>/final.pt`) load right away in Stage 2, because both use the same layer names and normalize inside the model. The per-image predictions are about 400 MB so they are not in git, but the commands above make them again.

**Compute:** Stage 1 took about 9 GPU hours on T4 for all 6 models. Stage 2 takes about 40 minutes per model on a Kaggle T4.

## Reports

- [report/final_report.pdf](report/final_report.pdf): the final report (PDF), made from [report/main.tex](report/main.tex) on Overleaf
- [docs/final_report.md](docs/final_report.md): the same report in Markdown
- [docs/progress_report.md](docs/progress_report.md): Stage 1 report (Kirtan)
- [docs/stage2_report.md](docs/stage2_report.md): Stage 2 report with all the details (Yash)

## Who did what

- **Kirtan Patel (Member 1):** Stage 1. Model and training code, AugMix and CutMix, training all 6 models on Colab and Kaggle, training cost, seed summary and severity curves. In the report: Introduction, Related Work, Stage 1 method and results (RQ1, RQ2).
- **Yash Patel (Member 2):** Stage 2. BN-adapt and Tent code, the 3 test types, metrics and analysis, all the testing runs, E1 and E6. In the report: Stage 2 method and results (RQ3 to RQ5, E6).
- **Together:** Discussion, Conclusion, figures and slides.

## Code we build on

- [AugMix](https://github.com/google-research/augmix)
- [Tent](https://github.com/DequanWang/tent)
- [RobustBench](https://github.com/RobustBench/robustbench)
