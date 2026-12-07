# Results of the paper

The result files behind every number, table and figure of the paper, in the format that the scripts of this repository write. Internal fields (host names, job identifiers, GPU identifiers, file paths and the `source` notes of the plotted data) were removed; all other values are unchanged. `bash run/paper.sh` regenerates the numbers of Tables I to III and Figs. 3 to 7 from this folder.

## simulation/

| File | Content | Produced by |
| --- | --- | --- |
| `main/summary.json` | main grid P1 (T1 and T2, seeds 0 to 9): per scheme and arrival rate the seed-averaged on-time rates (all, interactive, per tier, tier-meeting), miss rate of the started requests, fidelity, latency, batch size, running time per decision, capacity, and the LP upper bound | `sim/run.py`, `drl/evaluate.py`, `sim/augment_start.py`, `sim/metrics.py` |
| `main/stats_P1.json` | P1 capacities (curve and per seed), capacity ratios of CoDA and paired 95% t-intervals | `sim/sweep_tables.py` |
| `sweeps/summary.json`, `sweeps/stats_P2P8.json` | the same for the sweeps P2 to P8 (seeds 0 to 4; P8, the tier-weighted variants of CoDA, is not reported in the paper) | `sim/sweep2.py`, `sim/metrics.py`, `sim/sweep_tables.py` |
| `sweeps/settings.json`, `sweeps/params.json` | settings of every sweep point | `sim/sweep2.py` |
| `cert/cert_stats.json` | certificate gap of Proposition 1 at every decision of the CoDA runs of P1 (`total`: 342,434 decisions, gap zero in 89.90%, mean 0.132, largest 4; per scenario and rate in `rows`) | `sim/cert_stats.py` |

## drl/

| File | Content | Produced by |
| --- | --- | --- |
| `drl_summary.json` | training budget, selected checkpoint, validation curve, capacity and inference time per decision of D2SAC and PPO | `drl/summarize.py` |

## prototype/

| File | Content | Produced by |
| --- | --- | --- |
| `tune/chosen.json` | parameters of the baselines chosen in the simulator on the validation seeds | `prototype/g3_sim.py tune` |
| `full/summary.json`, `full/real/*.json` | mode full: 4 traces x 5 schemes on the V100 (per-request and per-call logs) and the analysis against the simulator | `prototype/g3_serve.py`, `prototype/g3_sim.py`, `prototype/g3_analyze.py` |
| `r2/summary.json`, `r2/real/*.json` | mode r2: the CoDA of the paper on the same 4 traces | as above |

## figures/

| File | Content | Produced by |
| --- | --- | --- |
| `figdata.json` | every plotted number of Figs. 4 to 7 and the layout (`fig_motiv_a` and `fig_motiv_b` belong to an earlier draft and are not used in the paper) | `sim/plot_figs.py` |
| `fig8_data.json` | every plotted number of Fig. 3 (the file name follows an earlier figure order) | `prototype/g3_fig8.py` |

## Other folders

| File | Content | Produced by |
| --- | --- | --- |
| `quality/summary.json`, `quality/cmmd.json` | CLIP score, image cosine to the 50-step image and CMMD versus the number of denoising steps | `quality/g1_gen.py`, `quality/g1_cmmd.py` |
| `theory/check_summary.json` | numerical check of Theorem 1 and Proposition 1 | `theory/check.py` |
