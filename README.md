# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing

**Author:** Huang Zhen | **Last modified:** 2026-12-07

This repository contains the code and the result data of the paper. AI-generated content (AIGC) services such as text-to-image generation are offloaded to mobile edge computing servers, where every request has a deadline and a quality tier that sets its denoising steps, and step-level batching lets requests at different denoising steps share one model call. The paper fixes the batch size first, so that all calls last equally long and the requests interact only through the positions of each call (count decoupling), gives a necessary and sufficient condition for a set of requests to all finish on time, and proposes CoDA, which enumerates batch sizes, selects an admitted set for each by this condition, and upper-bounds the on-time requests. The code implements:

- **The simulator** (Sections II and V-A): measured call model (4) of Stable Diffusion on a V100, request traces of the scenarios T1 and T2 with quality tiers of 8, 15 and 25 steps, per-call text encoding and VAE decoding, and the shared downlink with preemptive EDF.
- **CoDA** (Section IV, Algorithm 1): the Horn-type condition (10) of Theorem 1 and the exact test (Section IV-A), the admission by the Moore-Hodgson algorithm with backfill and the certificate of Proposition 1 under the aggregate constraint (13) (Section IV-B), the generation deadlines derived backward through the shared downlink by (14), the incumbent candidate and the candidate selection (15) (Section IV-C).
- **The compared schemes** of Section V-A: Batch Denoising, TetriServe, ORCA-style continuous batching (ORCA in the figures), EdgeT2I, Gao et al., PPO and D2SAC, Tuned EDF-k with admission (Tuned EDF-k in the figures), Fixed-k EDF, EDF without batching, CoDA without admission, CoDA with EDF batching, Fluid test E, F-defer, F-drop, and the LP upper bound.
- **The experiments** of Section V: the V100 prototype (Section V-B, Fig. 3), the main grid with Table I and Fig. 4 (Section V-C), the sweeps of Figs. 5 and 6 and the tier mixes and models (Section V-D), Fig. 7, Table II and the certificate statistics (Section V-E), the running times of Table III (Section V-F), and the numerical check of Theorem 1 and Proposition 1.

Every number of Tables I to III and every result figure (Figs. 3 to 7) can be regenerated on a CPU in a few minutes from the stored results in `paper_results/`.

## Contents

| Path | Content |
| --- | --- |
| `sim/engine.py`, `sim/model.py`, `sim/workload.py` | Discrete-event engine, call model from the measured timing, request traces |
| `sim/policies/coda.py`, `sim/policies/horn.py` | CoDA and the condition (10) of Theorem 1 |
| `sim/policies/` (other files) | Compared schemes: `bdroll.py` Batch Denoising, `rules.py` A to E (EDF without batching, ORCA, Fixed-k EDF, Tuned EDF-k with admission, Fluid test E), `fluid_f.py` F-defer and F-drop, `ts.py` TetriServe, `edget2i.py` EdgeT2I, `gao.py` Gao et al. |
| `sim/run.py`, `sim/configs/` | Runner of the main grid (setting P1) and its validation runs |
| `sim/tune_cd.py`, `sim/sweep2.py`, `sim/ub.py` | Parameters of Fixed-k EDF and Tuned EDF-k selected on the validation seeds, sweeps P2 to P8, LP upper bound |
| `sim/startrec.py`, `sim/augment_start.py` | Start-step record of every request and its addition to the DRL runs |
| `sim/metrics.py`, `sim/sweep_tables.py`, `sim/numbers_table.py`, `sim/cert_stats.py`, `sim/plot_figs.py` | Capacities, paired statistics, numbers of the tables, certificate statistics, Figs. 4 to 7 |
| `sim/recheck.py`, `sim/tests/` | Independent recomputation of the capacities and unit tests on hand-checkable instances |
| `sim/rl_env.py`, `drl/` | Environment of the DRL schemes, D2SAC and PPO training, validation and evaluation |
| `theory/check.py` | Numerical check of Theorem 1 and Proposition 1 |
| `quality/` | Quality versus denoising steps (CLIP score, image cosine to the 50-step image, CMMD) on one V100 |
| `timing/bench.py` | Per-call timing of UNet, VAE and text encoder on one GPU |
| `prototype/` | GPU prototype: real step-level batching on one V100 driven by the schedulers of `sim/`, simulator replay, analysis and Fig. 3 |
| `data/` | Measured timing, quality table, JPEG sizes of the generated images, prompts |
| `run/` | The experiments in order (see below) |
| `paper_results/` | The result files behind every number, table and figure (see `paper_results/README.md`) |

### Scheme names in the code

| Paper (figures and tables) | Registry entry in `sim/run.py` and the result files |
| --- | --- |
| CoDA | `CoDA` |
| Batch Denoising | `BD-roll-full` (main grid), `BD-roll-4` (sweeps) |
| TetriServe | `TS` |
| ORCA-style continuous batching (ORCA) | `B` |
| EdgeT2I | `ET` |
| Gao et al. | `GAO` |
| PPO, D2SAC | `PPO`, `D2SAC` |
| Tuned EDF-k with admission (Tuned EDF-k) | `D` |
| Fixed-k EDF | `C` |
| EDF without batching | `A` |
| CoDA without admission | `CoDA-M1` |
| CoDA with EDF batching | `CoDA-edf_lrw` |
| Fluid test E, F-defer, F-drop | `E`, `F-defer`, `F-drop` |
| LP upper bound | `UB` |

## Installation

Python 3.10 with numpy, scipy, networkx and matplotlib for the simulator, the analyses and the figures (CPU), and torch, diffusers, transformers and Pillow for the GPU parts and the DRL schemes.

```bash
python -m venv envs/coda
source envs/coda/bin/activate
pip install -r requirements.txt
```

## Data

- `data/timing_v100_s4.json` (call times of the SD 2.1 UNet at 512^2, VAE and text encoder on a V100), `data/quality_s4.json` (quality per step count) and `data/jpeg_bits_s2.json` (JPEG sizes of 1,800 generated 512^2 images) are the measured inputs of the simulator. `data/timing_v100_sd21_768.json` and `data/timing_v100_sd15_512.json` (model sweep P5) come from `timing/bench.py`.
- `data/prompts_s2.jsonl`: the 150 prompts (one per source image, 75 from GQA testdev and 75 from COCO val2014) used by `quality/` and `prototype/`.
- Weights for the GPU parts, under `weights/` (or `WEIGHTS=...`): the SD 2.1-base-zsnr checkpoint of DiffBIR (`diffbir/sd2.1-base-zsnr-laionaes5.ckpt`, the UNet), SD-Turbo (`sd-turbo/`, text encoder and VAE, and the SD 2.1 architecture for `timing/`), SD 1.5 (`sd15/`, `timing/` only) and CLIP ViT-L/14-336 (`clip-vit-large-patch14-336/`). They are available from the Hugging Face Hub and the DiffBIR release under their own licenses.
- Reference images for CMMD: the GQA testdev and COCO val2014 images named in `data/prompts_s2.jsonl`, under `data/img/gqa/` and `data/img/pope/`.
- A Times New Roman TrueType file for the figures (`FONT=...`).

## Reproducing the paper

All scripts take `PY` (interpreter), `PROCS` (worker processes) and `OUT` (output folder, default `results/`) from `run/env.sh` and write the same layout as `paper_results/`.

### 1. Numbers, tables and figures (CPU, a few minutes)

```bash
FONT=/path/to/times.ttf bash run/paper.sh                    # from paper_results/
RESULTS=results FONT=/path/to/times.ttf bash run/paper.sh    # from new runs
```

`results/paper/numbers.md` lists every number of Tables I to III and of the text of Section V with its source file, and `results/paper/figures/` holds Figs. 3 to 7 (EPS, PDF, PNG) with the plotted data (`figdata.json`, `fig8_data.json`), which are compared with the stored ones.

### 2. Simulations (CPU)

```bash
bash run/00_tests.sh            # unit tests
bash run/01_theory.sh           # Theorem 1 and Proposition 1 on random and enumerated instances
bash run/02_p1_validation.sh    # parameters of Fixed-k EDF and Tuned EDF-k on the validation seeds 100 to 102
bash run/03_p1.sh               # main grid: CoDA, ablations, compared schemes, LP upper bound (seeds 0 to 9)
bash run/04_drl.sh              # D2SAC (one GPU) and PPO, added to the main grid; Tables I and III
bash run/05_sweeps.sh           # sweeps P2 to P8 (seeds 0 to 4)
bash run/06_cert.sh             # certificate gap at every CoDA decision of the main grid
```

### 3. GPU experiments (one V100)

```bash
bash run/gpu_timing.sh          # call times for the model sweep P5
bash run/gpu_quality.sh         # quality versus steps and CMMD
bash run/gpu_prototype.sh       # prototype runs of Fig. 3 (needs the output of gpu_quality.sh)
```

## Where the numbers of the paper come from

| Paper item | File in `paper_results/` | Produced by |
| --- | --- | --- |
| Fig. 3 (V100 prototype, Section V-B) | `figures/fig8_data.json`, from `prototype/full/` and `prototype/r2/` (see Prototype modes below) | `run/gpu_prototype.sh`; figure by `prototype/g3_fig8.py` |
| Fig. 4 (on-time rate versus arrival rate, Section V-C) | `figures/figdata.json` (`fig_ontime_t1`, `fig_ontime_t2`) from `simulation/main/summary.json` | `sim/plot_figs.py` |
| Table I (capacity, capacity ratio, paired interval) | `simulation/main/stats_P1.json` | `run/03_p1.sh`, `run/04_drl.sh`; numbers by `sim/numbers_table.py` (section 1) |
| Fig. 5 (interactive share, batch cost ratio, Section V-D) | `figures/figdata.json` (`fig_cap_inter`, `fig_cap_beta`) from `simulation/sweeps/stats_P2P8.json` | `run/05_sweeps.sh`; `sim/plot_figs.py` |
| Fig. 6 (downlink bandwidth, burst ratio, Section V-D) | `figures/figdata.json` (`fig_cap_bw`, `fig_cap_burst`) from `simulation/sweeps/stats_P2P8.json` | `run/05_sweeps.sh`; `sim/plot_figs.py` |
| Tier mixes and models in Section V-D (P4, P5) | `simulation/sweeps/stats_P2P8.json`, `simulation/sweeps/summary.json` | `run/05_sweeps.sh`; `sim/numbers_table.py` (section 10) |
| Fig. 7 (interactive on-time rate, started-request miss rate, Section V-E) | `figures/figdata.json` (`fig_inter_ontime`, `fig_commit_miss`) from `simulation/main/summary.json` | `sim/plot_figs.py` |
| Table II (ablation, miss rates of the started requests) | `simulation/main/stats_P1.json`, `simulation/main/summary.json` (`commit_viol_rate`) | as Table I; `sim/numbers_table.py` (sections 1 and 3) |
| Certificate in Section V-E (zero in 89.90% of the 342,434 decisions, mean 0.132, largest 4) | `simulation/cert/cert_stats.json` (`total`) | `run/06_cert.sh` (replays the CoDA runs of the main grid, so it needs the output of `run/03_p1.sh`) |
| Table III (running time per decision, Section V-F) | `simulation/main/summary.json` (`rt_mean`, `rt_p99_max`, `rt_max`), `drl/drl_summary.json` (DRL inference) | `run/03_p1.sh`, `run/04_drl.sh`; `sim/numbers_table.py` (section 8) |
| Numerical checks of Theorem 1 and Proposition 1 (Sections III and IV-B) | `theory/check_summary.json` | `run/01_theory.sh` |
| Quality tiers and CMMD (Section II) | `quality/summary.json`, `quality/cmmd.json` | `run/gpu_quality.sh` |

## Implementation Details Not Repeated in the Paper

The paper describes the compared schemes and the sweeps briefly. The details below are those of the code and the stored results.

### Setup and metrics (Section V-A)

- The image sizes are drawn from 1,800 JPEG images of quality 90 produced with SD 1.5 and SD-Turbo at 512x512, with a mean of 79.7 KiB, from 30.7 to 161.3 KiB (`data/jpeg_bits_s2.json`).
- The capacity is read at the last crossing of the seed-averaged on-time rate curve with the 95% level, with linear interpolation. A seed whose on-time rate is below 95% at the lowest rate is recorded at that rate.
- The sweeps use five seeds and a rate grid refined around the 95% level, on which the default setting is rerun (`sim/sweep2.py`).

### Parameter selection

- All schemes are evaluated on seeds 0 to 9 in the main grid and on seeds 0 to 4 in the sweeps.
- Tuned EDF-k with admission and Fixed-k EDF select their parameters per scenario and arrival rate on the validation seeds 100 to 102 (`run/02_p1_validation.sh`, `sim/tune_cd.py`). In the sweeps, Tuned EDF-k with admission and Batch Denoising do the same inside `sim/sweep2.py`.
- Every other scheme with a parameter grid takes its best configuration on every evaluation trace (`sim/run.py` keeps the best entry of the grid of the scheme).
- CoDA has no tuned numerical parameter. Its design options were selected on the validation seeds, and its margin of 2% and its candidate set of batch sizes are the same in all runs.

### Compared schemes

- **Batch Denoising** runs the STACKING heuristic in rolling execution on the shared EDF downlink in place of its bandwidth allocation, re-planned at every arrival, completion, and removal. It uses the measured T(r) and the best of its 48 configurations of batch model, step cap, ordering, dropping, and objective. In the sweeps, it uses the four configurations selected most often in the main comparison (`BD-roll-4`).
- **TetriServe** adapts its round-based grouped knapsack dynamic program to single-GPU step-level batching, where the configuration of a request is the size of its batch, and tunes the round length and the dropping rule.
- **ORCA-style continuous batching** batches all queued requests in arrival order up to 32 and drops either the expired requests or the requests that cannot finish alone.
- **EdgeT2I** sets the step count by its Lyapunov drift-plus-penalty rule and serves requests one at a time, tuned over its event and slotted modes, orderings, dropping rules, and penalty weights. The grid includes the option without its quality term, under which every request takes the step count of its tier.
- **Gao et al.**: the step count per request stream is selected by their queueing model and Monte Carlo tree search with annealing, verified against exhaustive search, and requests are served one at a time.
- **PPO** and **D2SAC** learn admission and the batch size from a 102-dimensional observation with 12 masked actions and the on-time requests of every call as the reward. They use the hyperparameters of their original works and the PPO defaults for the unspecified ones. Each is trained for one scenario, over 2,000 episodes of 300 s traces for PPO and for 57 min and 432,000 to 433,000 steps for D2SAC. Each is evaluated at its best checkpoint on the validation seeds. For PPO in T1, this best checkpoint is the initial network before any update, so the PPO rows of T1 come from the untrained policy. The other three models are trained checkpoints (`paper_results/drl/drl_summary.json`, entry `best`, where the PPO model of T1 has `env_steps` 0).
- **Training time of the DRL schemes**: PPO trains for 24.4 to 24.9 min per scenario on one CPU core, and D2SAC for 57.1 min per scenario on a V100.
- **Tuned EDF-k with admission** batches the k earliest-deadline requests, admits by a fluid test with a headroom, drops the requests that can no longer finish, and tunes k and the headroom. **Fixed-k EDF** drops the admission and tunes k and the dropping rule, and **EDF without batching** serves one request at a time.
- **CoDA without admission** keeps only the exact test and takes the largest batch size under which all live requests pass, rejecting an arrival when no batch size does. When no batch size passes at a call, it takes the one with the longest feasible prefix in deadline order. **CoDA with EDF batching** replaces least laxity first by earliest deadline first with ties to the most remaining steps.
- The **fluid-test schemes** select the batch size of every call by a fluid test on cumulative work with a tuned headroom and batch the earliest deadlines, without the backward pass (14) and the incumbent candidate. Fluid test E rejects an arrival when no batch size passes, and F-defer and F-drop apply admission by the Moore-Hodgson algorithm that defers or rejects the removed requests.
- The **LP upper bound** serves fractional steps with full knowledge of future arrivals under a relaxation of (4) on slots of 0.1 s with the lower convex envelope of T(r) and without downlink queueing.

### Sweeps (Section V-D)

- **Narrow downlink.** At 1 and 2 MHz, no candidate has v = 0 at 76 of 80,467 and 15 of 66,857 decisions, and 5 of 9,486 and 1 of 9,032 started requests of CoDA miss their deadlines, respectively.
- **Bursty arrivals.** The two-state Markov-modulated Poisson process keeps the mean rate, its high and low rates differ by a factor of 3 or 9, and each state lasts 10 s on average.
- **Models.** The runs with SD 1.5 at 512x512 and SD 2.1 at 768x768 scale the deadlines by T(1) of the model and the image sizes by the pixel count.
- **Gains of CoDA over Tuned EDF-k with admission** (the paper reports the gains over Batch Denoising):

| Sweep | Gain of CoDA over Tuned EDF-k with admission |
| --- | --- |
| Interactive share 0 to 80% (Fig. 5(a)) | 7.1% to 27.8% |
| Batch cost ratio 4.3 to 0.07 (Fig. 5(b)) | 10.5% to 68.7% |
| Downlink bandwidth 1, 2, 5, 20 MHz (Fig. 6(a)) | 18.1% to 29.5% |
| Burst ratio (Fig. 6(b)) | 27.8% under Poisson arrivals, 35.4% to 38.4% under bursts |
| Light and heavy tier mixes, T1 and T2 | 9.9% to 14.6% |
| SD 1.5 at 512x512 and SD 2.1 at 768x768, T1 and T2 | 7.3% to 33.1% |

## Notes

- **Configuration of the paper.** CoDA is the registry entry `CoDA` of `sim/run.py`: admission (M1) and Horn-aware Moore-Hodgson selection (M2) with the simulation-based reserve, least-laxity-first batching, deferral of removed requests and ties to the larger batch size; the step augmentation M3 is off (the default of `sim/policies/coda.py`). `CoDA-M1` (without admission) and `CoDA-edf_lrw` (EDF batching) are the ablations of Table II. The switches for M3 and the registry entries `CoDA+M3rho`, `CoDA-v*`, `C-*`, `CoDA-w*` and the DRL variants `D2SAC-g99` and `PPO-ent` are kept in the code and are not used in the paper. The sweep P8 (tier-weighted variants `CoDA-w1.5` and `CoDA-w2`) is run by `run/05_sweeps.sh` and stored with the other sweeps, but it is not reported in the paper.
- **Labels in the code.** G1 is the quality measurement (`quality/`), G2 the timing measurement (`timing/`), G3 the GPU prototype (`prototype/`) and G4 the DRL schemes (`drl/`); S2 and S4 name the preliminary measurements behind `data/jpeg_bits_s2.json`, `data/timing_v100_s4.json` and `data/quality_s4.json`. The script `prototype/g3_fig8.py` draws Fig. 3 of the paper, and `fig8_data.json` holds its plotted data; both names follow an earlier figure order. `sim/plot_figs.py` also draws two panels of an earlier draft (`fig_motiv_a`, `fig_motiv_b`) that the paper does not use.
- **Prototype modes.** Mode `full` runs the compared schemes and a CoDA configuration with M3 (`prototype/selected_coda.json`); mode `r2` runs the CoDA of the paper (`prototype/g3_common.py`, `R2_PARAM`) on the same traces, and Fig. 3(b) takes CoDA from `r2` and the other schemes from `full`. Fig. 3(a) pools the 49,891 denoising calls of the 20 runs of mode `full` (the four compared schemes and the CoDA configuration with M3) and of the 4 CoDA runs of mode `r2`. The stored CoDA runs of mode `full` were made with an earlier version of `sim/policies/coda.py`, so rerunning mode `full` with the current `sim/` gives other call sequences for its CoDA runs and therefore a different pool of calls for Fig. 3(a).
- **Wall-clock budgets.** D2SAC is trained for a fixed wall-clock time (`--minutes`), so its number of updates and its trained policy depend on the hardware and the load of the machine. PPO stops at 2,000 episodes within the same budget. Rerunning `run/04_drl.sh` therefore does not reproduce the D2SAC rows of Tables I and III and its curves bit for bit, the PPO rows are reproduced only if PPO again reaches 2,000 episodes within the budget and the training is deterministic on the machine used, and the inference times of both DRL schemes in Table III depend on the machine. All other simulator runs are deterministic for a given parameter set and seed.
- **Raw prototype runs** are stored uncompressed in `paper_results/prototype/*/real/`; `run/paper.sh` compresses copies for `prototype/g3_fig8.py`. Internal fields (host names, job identifiers, GPU identifiers and file paths) were removed from the stored result files; all other values are as written by the scripts.

## Third-party code

- **TetriServe** (github.com/DiT-Serving/TetriServe, MIT License): `sim/policies/ts.py` rewrites its round scheduler for one GPU with step-level batching; no code of TetriServe is included.
- **AGOD / D2SAC** (github.com/HongyangDu/AGOD, commit 00cf5e88, no license): `drl/d2sac.py` is written in plain PyTorch from the paper and the structure of that code; no code of AGOD is included.
- **Batch Denoising, EdgeT2I, Gao et al., ORCA, PPO**: implemented from the description in the respective papers.

## License

MIT License, see `LICENSE`. The weights, datasets and third-party code named above keep their own licenses.
