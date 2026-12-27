# Data

## alti.csv — DAHITI water levels of Lake Kossou (version used in the paper)

- Source: DAHITI, DGFI-TUM (https://dahiti.dgfi.tum.de), retrieved through the DAHITI API (version 2).
- Period: 3 August 2015 – 21 December 2025; 205 passes (SARAL/AltiKa, Sentinel-3A/B, Jason-3).
- Columns (semicolon-separated, dates day/month/year):
  - `DATE` — date of the satellite pass
  - `WATER_LEVEL` — water level (m)
  - `WSE_U` — formal uncertainty given by DAHITI (m)
- DAHITI series are revised over time: a new download can differ from this file. This file is the version on which every result of the paper is based. It is redistributed here for reproducibility; please cite Schwatke et al. (2015) and respect DAHITI's terms of use.

To download a current version with the code:

```bash
python kossou_forecast.py --data data --out results fetch --dahiti-id <ID> [--start 2015-08-03] [--end 2025-12-21]
```

## insitu.csv — not included

Daily in-situ readings of the Compagnie Ivoirienne d'Électricité (CIE), August 2015 – April 2022. Available from the corresponding author on reasonable request, with the CIE's agreement. Expected format: `DATE;IN_SITU_WL` (semicolon-separated, dates day/month/year, level in m).
