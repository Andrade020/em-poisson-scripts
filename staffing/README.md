# Ambulance staffing with missing call locations: replication code

Code, results and logs for "Ambulance staffing when emergency calls lack a location:
correcting, smoothing and stress-testing demand estimates". Comments inside the scripts are
in Portuguese; this file describes what each script does.

## Data

The Rio de Janeiro EMS data come from the public LASPATED replication package that accompanies
Guigues et al. (2026, Scientific Reports 16:19120). Place (or link) that package as
`LASPATED_Replication/` in the working directory. The scripts read
`LASPATED_Replication/Data/sorted_events.csv` (located calls with time stamps and coordinates),
`LASPATED_Replication/Data/bases.csv` (34 ambulance bases) and
`LASPATED_Replication/Missing_Data/Rect10x10/{missing_calls,arrivals,info,pop}.dat`.
In the aggregated `.dat` files the period index of each cell is the rank among periods with
at least one call in that cell, not the calendar week; the scripts therefore use totals and
the number of days of each weekday as exposure.

## Scripts (run from this folder; Python 3.10, NumPy, SciPy, pandas, matplotlib)

| script | produces |
|---|---|
| `rio_v2_dados.py` | data loading; nearest-base assignment of each located call; exposures |
| `rio_v2_fila.py` | Erlang loss/delay formulas, modified offered load, staffing rules, discrete-event simulation |
| `verifica_v2.py` | independent checks of the queueing code -> `resultados_verifica_v2.json` |
| `rio_v2_exp.py` | all experiments; stages `disp suav principal sens delta fronteira pares apertado cenarios` -> `resultados_rio_v2_<stage>.json`, `rio_v2_planos.npz` |
| `tabelas_v2.py` | every number and table of the manuscript -> `../paper/v2/numeros.tex`, `../paper/v2/tab_*.tex` |
| `figuras_v2.py` | Figures 1-3 -> `../paper/v2/fig_*.pdf` |
| `esparsidade_rio.py` | cell sparsity at the 10x10 grid resolution (needs `../dados/rio_operacional.py`) |
| `perm_mnar_tipo.py` | Chicago permutation test stratified by crime type and hour (needs `../dados/pipeline.py`, `../dados/perm_mnar.py` and the Chicago data) |
| `modelo4_S.py` | population-allocation model: sensitivity of the sample-average estimates to the number of samples S (Supplementary Material) |
| `checa_teoria.py`, `checa_nivel.py` | numerical checks of theoretical statements (Supplementary Material) |

Mapping to the manuscript: Table 1, Figure 1(b) and Figure 2 (`principal`); Table 2 (`sens`);
Table 3 and Figure 3 (`fronteira`); Table 4 (`pares`); Table 5 (`apertado`, delta rows);
Table 6 (`cenarios`, `apertado`); Section 4.5 (`suav`); Section 5 (`perm_mnar_tipo.py` and the
Chicago scripts in `../dados`). The `logs/` folder holds the logs of the runs reported.
All seeds are fixed in the scripts.
