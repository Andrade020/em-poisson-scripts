"""Desvio de teste (2017) das previsoes de 2016 depois de reescalar cada previsao ao total
de 2017 de cada prioridade: separa o padrao espaco-temporal do nivel (pedido do parecerista
externo 2, 11/12/2026). Usa as mesmas escolhas da etapa suav de rio_v2_exp.py."""
import json
import numpy as np
import rio_v2_dados as rd
import rio_v2_exp as X

P = X.preparar()
ev = P["ev"]
t16 = ev.dia < X.FIM_2016
te = (ev.dia >= X.FIM_2016) & (ev.dia < 731)
N16, Nte = rd.exposicao(ev.dia[t16]), rd.exposicao(ev.dia[te])
M116, M1te = rd.contagens(ev, P["R"], t16), rd.contagens(ev, P["R"], te)
ph = np.zeros_like(P["phat"])
sv = json.load(open("resultados_rio_v2_suav.json"))
modo, om = sv["escolha"]["modo"], sv["escolha"]["omega"]
L16 = M116 / (N16 * rd.DT)
B16 = X.linha_base(L16)
S16 = np.stack([X.penalizado_log(M116[c], N16, ph[c], om, P["A"], modo) for c in range(rd.C)])
out = {}
for nome, lam in (("C", L16), ("B", B16), ("S", S16)):
    mu = Nte * rd.DT * np.maximum(lam, X.PISO)
    f = M1te.sum((1, 2)) / mu.sum((1, 2))                 # um fator por prioridade
    mu = mu * f[:, None, None]
    y = M1te
    out[nome] = float(2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y - mu)).sum())
vals = sorted(v for k, v in sv["desvio_validacao"].items() if "|" in k)
out["validacao_tres_melhores"] = vals[:3]
print(out)
json.dump(out, open("resultados_suav_nivel.json", "w"), indent=2)
