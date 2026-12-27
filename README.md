# Daily forecasting of Lake Kossou water levels from open-access satellite altimetry

Code, data, results and online supplementary material of the paper:

> N. Diabate, K.J. Ayikpa, M. Diaby, F.K. Kouame. *A Deep Learning Framework for Daily Forecasting of Lake and Inland Reservoir Water Levels Using Open-Access Satellite Altimetry: Application to Lake Kossou, Côte d'Ivoire.* OPT-iv2026 (ICDTDE2026), Springer (in press).

The framework downloads DAHITI water levels through the DAHITI API, screens gross altimetric errors with a calibrated causal test at each new satellite pass, rebuilds a daily series with a PCHIP–Monte Carlo operator, and issues 30-day probabilistic forecasts with recurrent networks (SimpleRNN, LSTM, GRU; 1,000-member ensembles). Forecasts are evaluated as in operation, at the real satellite pass dates, against persistence, climatology, persistence + climatological change and a ridge model.

![Framework](figures/Fig2_framework.svg)

## Contents

| Path | Content |
|---|---|
| `kossou_forecast.py` | All the code, in one file (data retrieval, reconstruction, outlier test, networks in NumPy, experiment, evaluation, sensitivity analyses, in-situ hindcast, figures) |
| `data/alti.csv` | DAHITI series of Lake Kossou used in the paper (205 passes, 3 Aug 2015 – 21 Dec 2025); see `data/README.md` |
| `results/main/tables/` | Result tables of the main experiment (test: 55 issue dates, Aug 2023 – Nov 2025) |
| `results/hindcast/tables/` | Result tables of the hindcast scored against in-situ data (38 issue dates, Aug 2020 – Mar 2022) |
| `figures/` | Figures of the paper and of the supplement (SVG) |
| `docs/Supplementary_Material.pdf` | **Online supplementary material** cited in the paper as S1–S12 (pseudo-code, sensitivity analyses, full tables, Figs. S1–S2) |

## Requirements

Python ≥ 3.9 with numpy, pandas, scipy and matplotlib (`pip install -r requirements.txt`). No deep-learning library is needed: the networks are written in NumPy. All random draws use fixed seeds.

## Usage

```bash
# 1. Download the DAHITI series (free account and API key: https://dahiti.dgfi.tum.de)
export DAHITI_API_KEY=...            # or: --key-file path/to/key.txt
python kossou_forecast.py --data data --out results fetch --dahiti-id <ID> --end 2025-12-21

# 2. Run everything (about 40 min on 2 CPU cores)
python kossou_forecast.py --data data --out results all
```

Single tasks: `main`, `hindcast`, `sensitivity`, `persistence`, `figures` (SVG by default; `--fig-format pdf|png`), `gradients` (finite-difference check of the networks). `fetch` keeps the raw API answer in `data/raw/` with a time stamp, because DAHITI series are revised over time; `--end 2025-12-21` keeps the period of the paper. The version used in the paper is the one in `data/alti.csv`.

## In-situ data

The daily in-situ readings of the Compagnie Ivoirienne d'Électricité (CIE) are used only for calibration (outlier threshold, error models, reliability threshold) and for the hindcast. They are **not** included in this repository; they are available from the corresponding author on reasonable request, with the CIE's agreement. With them, place `insitu.csv` (`DATE;IN_SITU_WL`, day-first dates) in `data/` to rerun the experiments. Without them, the result tables in `results/` allow every number of the paper to be checked.

## Citation

Please cite the paper (see `CITATION.cff`) and, for the altimetry data, Schwatke et al. (2015), *Hydrol. Earth Syst. Sci.* 19, 4345–4364, https://doi.org/10.5194/hess-19-4345-2015.

## Use of generative AI

Parts of the code (outlier test, evaluation, NumPy port of the authors' networks, API request) were written with Claude (Anthropic) under the authors' direction. The authors checked the code (gradient check, comparison with their original code) and every reported number.

## Contact

Nagbégna Diabate, Université Virtuelle de Côte d'Ivoire — nagbegna.diabate@uvci.edu.ci

## License

Code: MIT (see `LICENSE`). DAHITI data: DGFI-TUM, subject to DAHITI's terms of use.
