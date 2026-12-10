# -*- coding: utf-8 -*-
"""
Variante do teste de permutacao (perm_mnar.py) pedida na rodada 1 de pareceres:
o nulo do modelo e p_{c,t}, entao as flags de faltante sao permutadas dentro de cada
estrato (tipo de crime x hora-da-semana), preservando p por tipo e por hora. Tambem
relata a deviance de zona dentro de cada um dos 5 tipos mais frequentes.
Saida: resultados_perm_mnar_tipo.json.
"""
import json
import numpy as np
from pipeline import load_chicago, prepare
from perm_mnar import deviance_zone

R = 200

if __name__ == "__main__":
    df = prepare(load_chicago())
    lab = df[df["zone_known"].notna()]
    zones = sorted(lab["zone_known"].unique())
    zidx = {z: k for k, z in enumerate(zones)}
    zi = lab["zone_known"].map(zidx).to_numpy()
    tipos = lab["type"].astype("category").cat.codes.to_numpy()
    estrato = tipos.astype(np.int64) * 168 + lab["tow"].to_numpy()
    miss = lab["miss"].to_numpy().astype(bool)
    I = len(zones)
    n_i = np.bincount(zi, minlength=I).astype(float)

    def dev(flags):
        m_i = np.bincount(zi[flags], minlength=I).astype(float)
        return deviance_zone(m_i, n_i)

    d_obs = dev(miss)
    ordem = np.argsort(estrato, kind="stable")
    cortes = np.flatnonzero(np.diff(estrato[ordem])) + 1
    grupos = np.split(ordem, cortes)
    rng = np.random.default_rng(1)
    exc = 0
    for r in range(R):
        perm = miss.copy()
        for idx in grupos:
            if len(idx) > 1:
                perm[idx] = rng.permutation(miss[idx])
        if dev(perm) >= d_obs:
            exc += 1
    por_tipo = {}
    nomes = lab["type"].astype("category").cat.categories
    top = np.argsort(-np.bincount(tipos))[:5]
    for k in top:
        s = tipos == k
        m_i = np.bincount(zi[s & miss], minlength=I).astype(float)
        nn = np.bincount(zi[s], minlength=I).astype(float)
        ok = nn > 0
        por_tipo[str(nomes[k])] = dict(eventos=int(s.sum()), faltantes=int((s & miss).sum()),
                                       deviance_zona=round(deviance_zone(m_i[ok], nn[ok]), 1),
                                       gl=int(ok.sum() - 1))
    out = dict(deviance_observada=round(d_obs, 1), estratos=len(grupos), permutacoes=R,
               excedencias=int(exc), p_valor_perm=round((exc + 1) / (R + 1), 3),
               por_tipo=por_tipo)
    print(json.dumps(out, indent=1, ensure_ascii=False))
    json.dump(out, open("resultados_perm_mnar_tipo.json", "w"), indent=1, ensure_ascii=False)
