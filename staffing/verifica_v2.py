"""Checagens independentes do modulo rio_v2_fila (revisto na rodada 2 de pareceres)."""
import json
import math
import time
import numpy as np
from rio_v2_fila import (erlang_b, servidores, servidores_espera, carga_mol, plano_turnos,
                         repartir, Rede, simular)

out = {}


def b_direto(c, a):
    t = [math.exp(k * math.log(a) - math.lgamma(k + 1)) if a > 0 else float(k == 0) for k in range(c + 1)]
    return t[-1] / sum(t)


def c_direto(c, a):
    B = b_direto(c, a)
    return c * B / (c - a * (1 - B))


out["erlangB_max_erro"] = float(max(abs(erlang_b(c, a) - b_direto(c, a))
                                    for c in range(0, 15) for a in [0.1, 0.7, 2.5, 6.0]))
ok = True
for a in np.linspace(0, 12, 121):
    c = servidores(np.array([a]), 0.05)[0]
    cb = 0 if a == 0 else min(k for k in range(1, 100) if b_direto(k, a) <= 0.05)
    ok &= (c == cb)
out["servidores_forca_bruta"] = bool(ok)
ok = True
for a in np.linspace(0.13, 30, 60):  # evita o empate exato a=0,1 com c=1 (P(espera)=a)
    c = servidores_espera(np.array([a]), 0.10)[0]
    cb = min(k for k in range(int(a) + 1, 120) if c_direto(k, a) <= 0.10 + 1e-12)
    ok &= (c == cb)
out["servidores_espera_forca_bruta"] = bool(ok)
out["servidores_carga_zero"] = int(servidores(np.array([0.0]), 0.05)[0])

lam = np.full((1, 336), 3.0)
for d in ["exp", "det", "lognorm"]:
    out[f"mol_constante_{d}_max_erro"] = float(np.abs(carga_mol(lam, 1.0, d) - 3.0).max())

c = np.random.default_rng(1).integers(0, 5, size=(3, 336))
ct = plano_turnos(c)
out["turnos_dominam"] = bool((ct >= c).all())
lam3 = np.random.default_rng(2).uniform(0, 4, size=(4, 336))
fr = np.random.default_rng(3).integers(0, 30, size=336)
rep = repartir(fr, lam3, 1.0)
out["repartir_preserva_frota"] = bool((rep.sum(0) == fr).all())


def dist_plana(lat1, lon1, lat2, lon2):
    return np.hypot(np.asarray(lat1) - np.asarray(lat2), np.asarray(lon1) - np.asarray(lon2))


# rede trivial: uma base e todas as chamadas sobre ela (viagem = 2 min de saida)
pts = np.zeros(200)
rede1 = Rede(pts, pts, np.zeros(200, int), np.array([0.0]), np.array([0.0]), dist_plana)
t0 = time.time()
res = simular(lam, np.full((1, 336), 5), rede1, tau=1.0, semanas=40, seed=3)
# rodada longa (5 x 400 semanas): a ocupacao e 2 min fixos + residual exponencial, entao o
# sistema e M/G/5 com CV um pouco abaixo de 1 e a probabilidade de espera fica perto de Erlang C
longas = [simular(lam, np.full((1, 336), 5), rede1, tau=1.0, semanas=400, seed=10 + k)["frac_fila"] for k in range(5)]
out["sim_frac_fila_longa_media"] = float(np.mean(longas))
out["sim_frac_fila_longa_dp"] = float(np.std(longas, ddof=1))
out["sim_seg"] = round(time.time() - t0, 2)
# tempo ocupado = viagem (2 min) + residual com media 1 h - 2 min => media 1 h: M/M/5 aprox.
out["sim_frac_fila"] = res["frac_fila"]
out["erlangC_teorico"] = c_direto(5, 3.0)
out["sim_utilizacao"] = res["utilizacao"]
out["utilizacao_teorica"] = 3.0 / 5
out["sim_horas_amb_semana"] = res["horas_amb_semana"]

# viagem longa: 30 min ate a chamada; o residual nao pode ser liberado antes da chegada.
# Com uma ambulancia e chamadas raras, a ocupacao media por chamada >= 30 min.
rede2 = Rede(np.full(50, 1.0), np.zeros(50), np.zeros(50, int), np.array([0.0]), np.array([0.0]),
             lambda a, b, c, d: dist_plana(a, b, c, d) * (30 - 2) * 30 / 60 / 1.3)
r2 = simular(np.full((1, 336), 0.2), np.full((1, 336), 1), rede2, tau=1.0, semanas=20, seed=4)
out["viagem_longa_resp_media_min"] = r2["resp_media_min"]
out["viagem_longa_utilizacao"] = r2["utilizacao"]
out["viagem_longa_utilizacao_minima"] = 0.2 * 0.5           # pelo menos 30 min por chamada

for k, v in out.items():
    print(f"{k}: {v}")
json.dump(out, open("resultados_verifica_v2.json", "w"), indent=2)
