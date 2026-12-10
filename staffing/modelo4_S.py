"""Modelo 4 (alocacao por populacao): o que o EM exato da SAA realmente estima.

Pedido do parecerista R2 (rodada 1): (a) tamanho efetivo das responsabilidades gamma
no ponto fixo; (b) estimativas com S crescente (30, 300, 3000), ja que com S fixo o
maximizador da log da media amostral nao e consistente para o da log da esperanca.

Mesma geracao de dados de em-poisson-scripts/em_experiment/em_vs_pg_model4.py (semente 42,
escala pequena I=25, T=4, N=100), M-step fechado do Algoritmo 2.
"""
import json
import numpy as np
from scipy.special import gammaln, logsumexp

import sys
I, T, N = (int(x) for x in sys.argv[1:4]) if len(sys.argv) > 3 else (25, 4, 100)
D = 0.5
SS = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [30, 300, 3000]
TAG = "" if len(sys.argv) <= 3 else f"_{I}x{T}x{N}"
rng = np.random.default_rng(42)
pop = rng.uniform(0.5, 2.0, size=I)
pi = pop / pop.sum()
zone_high = np.zeros(I, bool); zone_high[: I // 2] = True
tfac = 1.0 + 0.5 * np.sin(2 * np.pi * np.arange(T) / T)
lam_true = np.where(zone_high[:, None], 2.0, 0.8) * tfac[None, :]
M1 = np.zeros((I, T, N), int); M0 = np.zeros((T, N), int)
for t in range(T):
    for n in range(N):
        X = rng.poisson(lam_true[:, t] * D)
        miss = rng.binomial(X, 0.30)
        M1[:, t, n] = X - miss
        M0[t, n] = miss.sum()


def amostras(S, seed):
    r = np.random.default_rng(seed)
    Ms = np.zeros((S, I, T, N), np.int16)
    for t in range(T):
        for n in range(N):
            if M0[t, n] > 0:
                Ms[:, :, t, n] = r.multinomial(M0[t, n], pi, size=S)
    return Ms + M1[None].astype(np.int16)


def em(A, iters=3000, tol=1e-12):
    S = A.shape[0]
    LGA = gammaln(A.astype(float) + 1).sum(axis=1)                 # (S,T,N)
    lam = np.full((I, T), M1.sum() / (N * D * I * T) + 0.5)
    fv_old = np.inf
    for k in range(iters):
        logw = np.einsum("sitn,it->stn", A, np.log(lam * D)) - LGA
        lse = logsumexp(logw, axis=0)
        fv = N * D * lam.sum() - (lse - np.log(S)).sum()
        g = np.exp(logw - lse[None])
        C = np.einsum("stn,sitn->it", g, A)
        lam = np.maximum(C / (N * D), 1e-12)
        if abs(fv_old - fv) < tol * max(abs(fv), 1):
            break
        fv_old = fv
    ess = 1.0 / (g ** 2).sum(axis=0)                                 # (T,N)
    return lam, fv, ess, k + 1


out = {"S": {}}
ref = {}
for S in SS:
    reps = []
    for rep in range(3 if S < max(SS) else 1):
        A = amostras(S, 1000 * S + rep)
        lam, fv, ess, it = em(A)
        reps.append(lam)
        del A
        out["S"].setdefault(str(S), []).append(dict(
            iteracoes=it,
            ess_mediana=float(np.median(ess)),
            ess_p90=float(np.quantile(ess, 0.9)),
            frac_ess_menor_2=float((ess < 2).mean()),
            rmse_vs_verdade=float(np.sqrt(((lam - lam_true) ** 2).mean())),
        ))
        print(S, rep, out["S"][str(S)][-1], flush=True)
    ref[S] = reps
lam_ref = ref[max(SS)][0]
for S in [s_ for s_ in SS if s_ != max(SS)]:
    out[f"dif_rel_media_vs_Smax_S{S}"] = [float(np.abs(l / lam_ref - 1).mean()) for l in ref[S]]
    out[f"dif_rel_max_vs_Smax_S{S}"] = [float(np.abs(l / lam_ref - 1).max()) for l in ref[S]]
print({k: v for k, v in out.items() if k != "S"})
json.dump(out, open(f"resultados_modelo4_S{TAG}.json", "w"), indent=2)
