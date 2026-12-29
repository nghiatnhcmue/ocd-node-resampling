# ocd-node-resampling

Code, data and results for adding missing memberships to overlapping community covers.

- **Authors:** Ngoc-Nghia Tran, Hung C. Nguyen, Nguyen Minh Hai, Quang-Thinh Bui

## Method

The input is a weighted graph and a cover produced by any community detector. Existing memberships are never removed.

1. Each pair of a node `u` and a community `C` that does not contain `u` gets a score: the Benjamini–Hochberg-adjusted upper-tail *p*-value of the edge weight from `u` to `C` under the continuous configuration model (CCM), on a −log10 scale, multiplied by the share of `u`'s weight that a local mixture model assigns to `C`, relative to the community with the largest share.
2. The threshold comes from node resampling (NR). Nodes are split into five folds. For each fold, all edges touching the fold are redrawn from the CCM, the detector is rerun, and the highest score of each redrawn node is recorded. The threshold is the smallest value reached by at most 2% of the redrawn nodes, and never below 0.5.
3. Pairs whose score on the original graph reaches the threshold are added.

Detectors tested: OSLOM, ClusterONE, Infomap (two-level), SLPA, BigCLAM, DANMF.

## Results

Mean overlapping NMI on 100 weighted LFR networks (`results/explore/E34.md`):

| Detector | Base | Fixed threshold 1.3 | Full null | NR |
|---|---|---|---|---|
| OSLOM | 0.697 | 0.701 | 0.706 | 0.704 |
| ClusterONE | 0.544 | 0.558 | 0.575 | 0.570 |
| Infomap | 0.463 | 0.484 | 0.512 | 0.506 |
| SLPA | 0.559 | 0.569 | 0.569 | 0.569 |
| BigCLAM | 0.594 | 0.600 | 0.609 | 0.606 |
| DANMF | 0.251 | 0.429 | 0.411 | 0.425 |

The full null redraws the whole graph twice and uses α = 0.025; NR uses five folds and α = 0.02. `results/q1/G2.md` compares them under equal settings: neither is better for all detectors.

The false-addition rate (FAR) is the fraction of resampled nodes, which belong to no community, that receive a membership. Averaged over graphs, the highest FAR of NR is 3.1% on LFR and 2.5% on Twitter. The full-null threshold reaches 12.2% on LFR.

What the results do not show:

- On 100 Twitter ego networks, only BigCLAM improves significantly.
- FAR is controlled on average, not for each network. The highest single-graph value is 16.8% on LFR and 20.5% on Twitter.
- FAR is not the false discovery proportion. Of all memberships added on LFR, 8.5% to 43.0% are wrong, depending on the detector.
- When external edges are much heavier than internal ones (µt = 0.2, µw = 0.4), NR lowers NMI for OSLOM, SLPA and BigCLAM. The gate in `results/q1/G7.md` reduces the loss for these three detectors only, and 40% of the memberships it adds for OSLOM are still wrong.
- The fixed threshold 1.3 needs no reruns and is often close to NR. On a second batch of 100 LFR networks, NR is significantly better than it only for ClusterONE and Infomap, and the gain of NR over the OSLOM base cover is not significant.
- On four yeast protein networks, NR raises NMI for SLPA and DANMF and leaves the other four detectors nearly unchanged.

## Layout

| Path | Content |
|---|---|
| `dotccm/` | CCM null model, *p*-values, mixture share, DOT-CCM |
| `methods/` | Wrappers for the six detectors |
| `wghac/` | Graph utilities used by the wrappers |
| `bench/` | Dataset loading, metrics, statistical tests, job runner |
| `experiments/` | Experiment scripts, listed below |
| `tools/` | Data preparation, summary and figure scripts, detector binaries (sources in `tools/SOURCES.tsv`) |
| `data/`, `data_extra/` | LFR networks and social ego networks |
| `results/` | Plans, reports, score tables and raw JSON files |
| `tests/` | Unit tests |

Most reports, plans and code comments are in Vietnamese. File and column names are in English.

## Setup

Tested on Ubuntu 22.04 (WSL2) with Python 3.10.12 and Java 17. ClusterONE needs `java` on `PATH`; the OSLOM and BigCLAM binaries need `libgomp1`. Check `java -version` before running: without Java, ClusterONE jobs are stored with an error and an empty cover.

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python3 -m pytest -q tests
```

## Running the experiments

Run from the repository root. Finished jobs are skipped, so an interrupted run can be restarted. The full set takes several days on five cores.

| Experiment | Command | Report |
|---|---|---|
| Main evaluation | `python3 -m experiments.explore_final run fresh3 ego_tw nocd_fb test2_n5000 test2 test1 fresh2 --workers 5`, then `score` with the same sets, then `report` | `results/explore/E34.md` |
| α and breakdown by LFR setting | `python3 -m experiments.explore_final_extra` | `results/explore/E34_EXTRA.md` |
| Number of calibration runs | `python3 -m experiments.explore_b run --workers 5`, then `report` | `results/explore/E35.md` |
| Twitter, 50% of nodes resampled | `python3 -m experiments.explore_pn50_tw run`, then `report` | `results/explore/E36.md` |
| *p*-values before and after detection | `python3 -m experiments.explore_audit` | `results/explore/E7.md` |
| Ablation of BH adjustment and mixture share | `python3 -m experiments.q2_supplement --phase ablation`, then `--phase report` | `results/explore/Q2_SUPPLEMENT.md` |
| DOT-CCM with NR | `python3 -m experiments.q1_dotccm run`, then `score`, `report` (`timing` on an idle machine) | `results/q1/G1.md` |
| Full null and NR under equal settings | `python3 -m experiments.q1_fn_nr run`, then `score`, `report` | `results/q1/G2.md` |
| Recovery of masked memberships | `python3 -m experiments.q1_inject oracle`, `detector`, `count`, then `score`, `report` | `results/q1/G3.md` |
| Protein networks | `python3 -m experiments.q1_ppi run` and `dot`, then `score`, `report` | `results/q1/G4.md` |
| Sensitivity of NR | `python3 -m experiments.q1_sens ratio` and `em`, then `score`, `report` | `results/q1/G5.md` |
| Running time, memory and FAR up to 10,000 nodes | `python3 -m experiments.idle_timing`, `python3 -m experiments.q1_scale far` and `time`, then `score`, `report` | `results/q1/G6.md` |
| Gate for heavy external edges | `python3 -m experiments.q1_gate dev`, `score dev`, `choose`, `held`, `score held`, then `report` | `results/q1/G7.md` |
| FAR bound and simulation | `python3 -m experiments.q1_theory sim` and `real` | `results/q1/THEORY.md` |

`results/q1/SUMMARY.md` collects the results of G1 to G7. Each of these experiments has a plan written before the run (for example `PLAN_G4.md`) and a report (`G4.md`). To check the main numbers in the reports, run `experiments/q1_check*.py`; these scripts recompute them from the raw result files, and for G6 also run a few jobs again.

Summary file and figures:

```bash
python3 -m tools.summary_numbers
python3 -m tools.figures
```

## Data sources

- Twitter and Facebook ego networks: [SNAP](https://snap.stanford.edu/data/).
- LFR networks: generated with the [LFR benchmark code](https://github.com/andrealancichinetti/LFRbenchmarks). Seeds are in the `MANIFEST.json` files.
- The sets `locked_kt1`, `locked_kt2` and `nocd_mag`, used only during development, are not included.
- Protein networks and reference complexes are not redistributed here. Download links and checksums are in `tools/SOURCES.tsv`, and the processing rules are in `data/THIET_KE.md`. `q1_ppi` expects the processed files in `data/kiem_tra_3/`.
