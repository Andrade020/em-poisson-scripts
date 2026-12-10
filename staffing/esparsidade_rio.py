"""Esparsidade das celulas (c,i,t) no Rio, na resolucao nativa do artigo-base.

Motivo (Rodada 2): o teorema e assintotico em N com d fixo. Como a verossimilhanca
se separa por celula, o que importa para a qualidade da aproximacao normal e a
contagem esperada por celula. Este script mede quantas chamadas localizadas cada
celula recebe no periodo todo (10x10 zonas, 336 janelas de meia hora, 3 prioridades)
e o mesmo depois de agregar por regiao de base (34 bases), como no experimento
operacional.
"""
import json
import numpy as np
from rio_operacional import load, regions, to_regions

M1, M0, Nw, pop, lat, lon = load()
C, I, W = M1.shape
ativas = M1.sum(axis=(0, 2)) > 0          # zonas com alguma chamada localizada
cel = M1[:, ativas, :]
tot = cel.sum(axis=(0, 2))
res = {
    "zonas_total": int(I), "zonas_com_chamada": int(ativas.sum()),
    "celulas": int(cel.size),
    "localizadas": int(M1.sum()), "sem_local": int(M0.sum()),
    "media_por_celula": float(cel.mean()),
    "mediana_por_celula": float(np.median(cel)),
    "frac_celulas_zero": float((cel == 0).mean()),
    "frac_celulas_ate_2": float((cel <= 2).mean()),
}
reg, R = regions(lat, lon)
lamR = to_regions(M1.sum(axis=0, keepdims=False)[None, :, :], reg, R)
celR = np.asarray(lamR)
res["regioes"] = int(R)
res["media_por_celula_regiao_janela_todas_prioridades"] = float(celR[celR.sum(axis=-1) > 0].mean()) if celR.ndim > 1 else None
for k, v in res.items():
    print(f"{k}: {v}")
json.dump(res, open("resultados_esparsidade_rio.json", "w"), indent=2)
