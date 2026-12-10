# -*- coding: utf-8 -*-
"""
Gerador da Tabela 4 (dose-resposta fora da amostra) para NYC, Chicago e Seattle.

Recria, num unico script, os numeros antes espalhados em
oos_corrigido_exposicao.json e resultados_dose_se.json (que nao tinham gerador).

Para cada (dataset, janela):
  - taxa de faltantes na janela;
  - folds = meses (leave-one-month-out), exposicao = dias observados / 7;
  - alvo = intensidade TOTAL (localizados + nao localizados) por hora-da-semana
    no mes de teste;
  - preditor "descartando" = taxa historica dos localizados;
  - preditor "corrigido (p_t)" = taxa historica do total (eq. fechada agregada);
  - ganho agregado = 1 - media_folds(MSE_corr) / media_folds(MSE_desc);
  - ganho por fold = 1 - MSE_corr/MSE_desc, media e erro-padrao entre folds.

NOTA (diagnostico 09/12/2026): o preditor corrigido do TOTAL e a media
historica dos totais; o teste mede o vies de descartar, nao a alocacao espacial.

Uso: python dose_resposta.py   (gera resultados_dose_resposta.json e imprime log)
"""
import json
import numpy as np
import pandas as pd
from pipeline import LOADERS, prepare, T_BINS

JANELAS = [
    ("seattle_2018", "seattle", "2018-01-01", None),
    ("chicago_2019", "chicago", "2019-01-01", None),
    ("nyc_2022", "nyc", "2022-01-01", None),
    ("nyc_2013", "nyc", "2013-01-01", "2019-12-31"),
]


def oos(df):
    months = sorted(df["month"].unique())
    mse_u, mse_c, gains = [], [], []
    for m in months:
        tr, te = df[df["month"] != m], df[df["month"] == m]
        wk_tr = tr["ts"].dt.date.nunique() / 7
        wk_te = te["ts"].dt.date.nunique() / 7
        if wk_tr < 4 or wk_te == 0:
            continue
        tot_tr = tr.groupby("tow").size().reindex(range(T_BINS), fill_value=0)
        m1_tr = (~tr["miss"]).groupby(tr["tow"]).sum().reindex(range(T_BINS), fill_value=0)
        obs_te = te.groupby("tow").size().reindex(range(T_BINS), fill_value=0) / wk_te
        lam_unc = m1_tr / wk_tr
        lam_ct = (tot_tr / wk_tr).where(m1_tr > 0, 0.0)
        eu = float(((lam_unc - obs_te) ** 2).mean())
        ec = float(((lam_ct - obs_te) ** 2).mean())
        mse_u.append(eu)
        mse_c.append(ec)
        gains.append(100 * (1 - ec / eu))
    g = np.array(gains)
    return dict(
        folds=len(g),
        mse_descartando=round(float(np.mean(mse_u)), 4),
        mse_corrigido_p_t=round(float(np.mean(mse_c)), 4),
        ganho_agregado_pct=round(100 * (1 - np.mean(mse_c) / np.mean(mse_u)), 3),
        ganho_fold_media_pct=round(float(g.mean()), 3),
        ganho_fold_se_pct=round(float(g.std(ddof=1) / np.sqrt(len(g))), 3))


if __name__ == "__main__":
    out = {}
    cache = {}
    for label, ds, ini, fim in JANELAS:
        if ds not in cache:
            cache.clear()
            cache[ds] = prepare(LOADERS[ds]())
        df = cache[ds]
        sel = df["ts"] >= pd.Timestamp(ini)
        if fim is not None:
            sel &= df["ts"] < pd.Timestamp(fim) + pd.Timedelta(days=1)
        d = df[sel]
        r = dict(janela=[ini, fim], n_eventos=int(len(d)),
                 taxa_faltantes_pct=round(100 * float(d["miss"].mean()), 3))
        r.update(oos(d))
        out[label] = r
        print(label, json.dumps(r, ensure_ascii=False), flush=True)
    json.dump(out, open("resultados_dose_resposta.json", "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
