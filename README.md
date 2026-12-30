# Degenerate Frank Matrices and Eigenvalue Error Diagnostics: code and results

Programs, settings, log files and results of the numerical experiments in

> H. Gökbaş, M. Zontul, B. Kuloğlu, S. Karateke, F. Yıldırım, *Degenerate Frank Matrices and Eigenvalue Error Diagnostics* (manuscript, 2026).

The experiments concern

1. the degenerate Frank matrix (DFM) as a test family with known, real, positive and simple
   eigenvalues whose conditioning is tuned by one parameter, and
2. error estimation for computed eigenvalues by one extra solve of an equivalent problem
   (the transpose, or a random symmetric permutation), compared with other estimators.

Raw data (test matrices, reference eigenvalues, computed spectra): https://doi.org/10.5281/zenodo.25790269

The test set contains DFMs, classical and random matrices, and all real nonsymmetric matrices of
the SuiteSparse Matrix Collection that satisfy the size and symmetry criteria in `src/config.json`.

## Repository layout

| Path | Content |
|---|---|
| `src/` | Code and settings (`config.json`; `config_quick.json` for a smoke test) |
| `dataset/` | Downloaded matrices, test matrices and multiprecision references (generated, not tracked) |
| `results/raw/` | Computed eigenvalues, timings, `environment.json` |
| `results/processed/` | Error measures derived from the raw files |
| `results/logs/` | One time-stamped log per step |
| `article/tables/`, `article/figures/` | Tables (`.tex`, `.csv`) and figures (`.pdf`, `.png`) |

Runs with `--quick` write to `results_quick/` only.

## Installation

Linux (or WSL2) with an NVIDIA GPU is recommended. Without a GPU the CPU solvers still run.

    conda create -n dfm python=3.12 -y
    conda activate dfm
    pip install -r src/requirements.txt

Optional GPU solvers (choose the packages that match your CUDA version):

    pip install torch
    pip install "cupy-cuda13x[ctk]"
    pip install "jax[cuda13]"

Missing libraries are skipped and reported in the log. The exact package versions of the published
run are in `requirements_lock.txt`.

The published run used a workstation with an Intel Core i9-12900 processor, 128 GB of memory and an NVIDIA GeForce
RTX 4080 (16 GB, driver 610.88), under Ubuntu 22.04 (Windows Subsystem for Linux) with Python 3.12.

## Reproducing the results

    cd src
    python run_all.py --quick          # smoke test
    python run_all.py                  # steps 1-6: solver accuracy
    python run_estimators.py           # steps 7-10: error estimators

An interrupted run continues where it stopped. Useful options: `--from-step N`, `--force`,
`--workers K`, `--offline`.

| Step | Script | Task |
|---|---|---|
| 1 | `01_download_data.py` | Select and download SuiteSparse matrices (n = 20-200) |
| 2 | `02_build_references.py` | Build test matrices and multiprecision reference eigenvalues |
| 3 | `03_run_experiments.py` | Run all solvers on A and A^T, timings, Sturm bisection |
| 4 | `04_process_results.py` | Error measures |
| 5 | `05_make_tables.py` | Tables |
| 6 | `06_make_figures.py` | Figures |
| 7 | `07_holdout.py` | Hold-out SuiteSparse matrices (n = 201-500) and references |
| 8 | `08_estimators.py` | Extra solves needed by the estimators |
| 9 | `09_estimator_report.py` | Comparison of the estimators, tables and figures |
| 10 | `10_diagnostics.py` | Errors of both solves at the worst eigenvalue; grouping of problem sequences |

Tables and figures can be rebuilt from the stored files, without a GPU:

    python run_all.py --from-step 4
    python run_estimators.py --from-step 9

These steps also need `dataset/matrices/` and `dataset/references/`; steps 1, 2 and 7 regenerate them.

If the download fails, place the Matrix Market archives from https://sparse.tamu.edu in
`dataset/suitesparse/raw/` as `Group__name.tar.gz` and add `--offline`.

## Method notes

- `numpy.linalg.eigvals` is not used: it converts float32 input to float64 internally.
- A reference belongs to the matrix after scaling and rounding to the tested format, so rounding of
  the input is not counted as solver error. It is computed at two precisions that must agree.
- An eigenvalue whose condition number does not converge with the working precision is treated as
  multiple (infinite condition number).
- fp16 and bfloat16 results are emulated (unbalanced QR iteration with every operation rounded).
  They are not hardware measurements.
- PyTorch, CuPy and JAX can call the same GPU routine. `backend_agreement` reports whether their
  results are bitwise identical; identical backends count as one solver.
- Timings refer to single matrices and include CPU-GPU transfer. `timing.csv`: F_n(1.01, lambda) with r = 0.5, all
  eigenvalues, one warm-up run and five repetitions, default number of threads.
- Spectra are compared with the optimal matching distance. Relative errors of single eigenvalues use the pairing
  that minimizes the sum of |v - w| / (|v| + |w|) (`metrics.py`).
- In the final sign decisions no degenerate Frank matrix is left out. An earlier version omitted 16 of them because
  their smallest eigenvalue was below 1e-20 |A|_2.

## Rules fixed before the hold-out data were seen

The primary set is the hold-out set. The target is the error of the eigenvalues computed for A,
divided by the 2-norm of A. A failure is an error above 1000u; every estimator raises an alarm above
1000u. Errors and estimates are clipped to [u, 2]. Symmetric matrices and matrices without a usable
reference are excluded. The limit on the number of hold-out matrices was raised from 100 to 120 at
the start of the full run so that all 112 matching matrices are included; at that time only a smoke
test on two of them had been run.

The hold-out set contains 58 closely related circuit matrices of the group Sandia (57 x oscil_dcop, oscil_trans_01).
Results are therefore also reported without this sequence; that split and step 10 were added after
the hold-out results had been seen.

## Data

Matrices are downloaded from the SuiteSparse Matrix Collection (https://sparse.tamu.edu) and are not
part of this repository; the data archive contains the selected matrices as dense arrays. Please cite the collection when using them.

## Final experiment (steps 11-13)

    python run_final.py --quick          # smoke test
    python run_final.py --select-only    # list the confirmation matrices, no computation
    python run_final.py

| Step | Script | Task |
|---|---|---|
| 11 | `11_confirm_data.py` | Confirmation set: SuiteSparse, n = 501-1000, at most three matrices per sequence |
| 12 | `12_final_runs.py` | Transpose, repeated permutations, perturbations, condition estimates |
| 13 | `13_final_report.py` | Comparison, test of the probability model, sign decisions |
| 14 | `14_example.py` | Introductory example (Table 1), run with `python 14_example.py` |
| 15 | `15_platoon_runs.py` | Engineering example: stability of a platoon of vehicles, all spectra |
| 16 | `16_platoon_report.py` | Engineering example: decisions, table and figure |
| 17 | `17_certify_references.py` | Rigorous error bounds for the references (ball arithmetic); `--large-only` checks only matrices with a large solver error |
| 18 | `18_review_checks.py` | Confidence intervals, unclipped factors, sign decisions, fp16 range, list of excluded matrices |

`sce.py` implements Algorithm 1 of Gudmundsson, Kenney and Laub (SIAM J. Matrix Anal. Appl. 18, 1997,
868-886) for single eigenvalues; the perturbed re-solves of step 12 correspond to their Algorithm 3
without its scaling. Errors and gaps are measured by the optimal matching distance. The rules of the
analysis are stated in the header of `13_final_report.py` and were fixed before the confirmation set was
evaluated. They must not be changed afterwards.

## Files that are not in the Git repository

Reference eigenvalues (`dataset/`) and the raw spectra (`results/raw/eigenvalues`, `estimators`, `final`,
`sturm_eigenvalues`) are excluded from Git because of their size. The report scripts 04, 09, 10, 13 and 16
read them; without them, rerun the computing steps. Processed results, tables and figures are included.
They are available on Zenodo: https://doi.org/10.5281/zenodo.25790269. Extracting `DFM_data.zip` in the project
folder restores them. `python pack_data.py` creates this archive.

## License and citation

The code is released under the MIT License (see `LICENSE`). The license does not cover the SuiteSparse
matrices, which are downloaded separately. Citation metadata are in `CITATION.cff`.
