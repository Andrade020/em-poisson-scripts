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

## How to run

From this folder, with Python 3.10, NumPy, SciPy, pandas and matplotlib:

```
export LASPATED=/path/to/LASPATED_Replication   # default: ./LASPATED_Replication
export SAIDA=out                                  # where tables, macros and figures go
python verifica_v2.py                             # checks of the queueing code (~1 min)
python rio_v2_exp.py                              # all stages at tau = 1 h (~1 h on a laptop)
python rio_v2_exp.py fronteira_tau2               # busy time of 2 h (run separately)
python rio_v2_exp.py pares_tau2                   # busy time of 2 h (run separately)
python tabelas_v2.py                              # numbers and tables -> $SAIDA
python figuras_v2.py                              # figures -> $SAIDA
```

The result JSONs and `rio_v2_planos.npz` of the reported runs are included, so
`tabelas_v2.py` and `figuras_v2.py` can be run without rerunning the experiments. The
Chicago results (`resultados_chicago.json`, `resultados_validacao_natural*.json`,
`resultados_perm_mnar_tipo.json`) are produced by the scripts in `../dados` from the
Chicago Data Portal "Crimes - 2001 to Present" file; copies are included here.

## Scripts

| script | produces |
|---|---|
| `rio_v2_dados.py` | data loading; nearest-base assignment of each located call; exposures |
| `rio_v2_fila.py` | Erlang loss/delay formulas, modified offered load, staffing rules, discrete-event simulation |
| `verifica_v2.py` | independent checks of the queueing code -> `resultados_verifica_v2.json` |
| `rio_v2_exp.py` | all experiments; stages `disp suav principal sens delta delta_fino fronteira fronteira_tau2 pares pares_tau2 apertado viagem turnos30 prioridade_agrupada dispersao cenarios r9 r9b r10 r11 mascara mascara2 r12` -> `resultados_rio_v2_<stage>.json`, `rio_v2_planos.npz` |
| `tabelas_v2.py` | every number and table of the manuscript -> `$SAIDA/numeros.tex`, `$SAIDA/tab_*.tex` (default `../paper/v2`) |
| `figuras_v2.py` | Figures 1-3 -> `$SAIDA/fig_*.pdf` (default `../paper/v2`) |
| `esparsidade_rio.py` | cell sparsity at the 10x10 grid resolution (needs `../dados/rio_operacional.py`) |
| `perm_mnar_tipo.py` | Chicago permutation test stratified by crime type and hour (needs `../dados/pipeline.py`, `../dados/perm_mnar.py` and the Chicago data) |
| `modelo4_S.py` | population-allocation model: sensitivity of the sample-average estimates to the number of samples S (Supplementary Material) |
| `checa_teoria.py`, `checa_nivel.py` | numerical checks of theoretical statements (Supplementary Material) |

Mapping to the manuscript:
- Table 1, Figure 1(b), Figure 2: `principal` (beta = 5%) and `r11` (beta = 20%).
- Table 2: `sens`, `dispersao` (beta = 5%) and `r11` (beta = 20%).
- Table 3 and Figure 3: `fronteira`, `fronteira_tau2`.
- Table 4: `viagem`, `turnos30`.
- Table 5: per-base `r9b`, proportional with floor `r10`, without floor `r9b`.
- Table 6 (sizing to a coverage target): `r12`.
- Table 7: `pares`, `pares_tau2`.
- Table 8: `apertado`, with the finer grid in `delta_fino`.
- Table 9: `cenarios`, `apertado`.
- Table 10: same fleet `r10`, same hours `r9`, constant fleet `r11`.
- Table 11: `mascara2` (`mascara` is an earlier version with two seeds).
- Section 4.2 text: thresholds, base-specific speeds and off-schedule hours `r11`; return travel `r9`;
  base-specific speeds with half dispatch share, fixed fleet at beta = 20% and load-share changes `r12`.
- Section 4.3 text: two-way dispatch shares `r9`; rebuilt plans and the planner's own coverage `r10`;
  pooled priorities `prioridade_agrupada`.
- Section 4.6: `suav`, `suav_nivel.py`; rate-scale smoother `r12`.
- Supplementary Table S1: `delta`.
- Section 5: `perm_mnar_tipo.py` and the Chicago scripts in `../dados` (`validacao_natural.py`,
  `validacao_natural_oos.py`).

The `logs/` folder holds the logs of the runs reported.
All seeds are fixed in the scripts.
