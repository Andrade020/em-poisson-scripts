"""Checagens numericas da Rodada 2 (teoria).

1. Nota de rodape do regime intermediario: se a_N/sqrt(N) -> inf, a_N/N -> 0 e
   Q theta0 != 0, entao (N/a_N)(theta_N - theta0) -> -I^{-1} Q theta0.
   Checado com dados "esperados" (contagens = medias), que isolam o vies.
2. Sanduiche do regime (iii) com Q theta0 = 0: (I+aQ)^{-1} I (I+aQ)^{-1} difere de
   (I+aQ)^{-1}; ou seja, a frase "o sanduiche nao se reduz a H^{-1} a menos que
   Q theta0 = 0" esta errada (nao se reduz nunca, para a>0 e Q != 0).
3. Termos cruzados lambda-p de Sigma_a no alvo penalizado (Q theta0 != 0): nao nulos.

Modelo minimo: um tipo, 3 zonas em linha (pesos w12=w23=1), 2 janelas num grupo
(W=1), D_t = 1. theta = (lambda[t,i], p[t]).
"""
import json
import numpy as np
from scipy.optimize import minimize

D = np.array([1.0, 1.0])
lam0 = np.array([[1.0, 2.0, 4.0], [1.5, 2.5, 3.0]])
p0 = np.array([0.3, 0.4])
T, Z = lam0.shape
d = T * Z + T


def unpack(th):
    return th[:T * Z].reshape(T, Z), th[T * Z:]


def build_Q():
    Q = np.zeros((d, d))

    def add(i, j, w):
        Q[i, i] += w; Q[j, j] += w; Q[i, j] -= w; Q[j, i] -= w

    # termos somam pares ordenados em eq:Q (fator 2), irrelevante para a checagem
    for t in range(T):
        add(t * Z + 0, t * Z + 1, 2.0)
        add(t * Z + 1, t * Z + 2, 2.0)
    for i in range(Z):
        add(0 * Z + i, 1 * Z + i, 2.0)
    add(T * Z + 0, T * Z + 1, 2.0)
    return 2 * Q  # theta'Q theta = soma dos quadrados ponderados (pares ordenados)


Q = build_Q()
th0 = np.concatenate([lam0.ravel(), p0])


def fisher(th):
    lam, p = unpack(th)
    I = np.zeros((d, d))
    for t in range(T):
        S = lam[t].sum()
        idx = slice(t * Z, (t + 1) * Z)
        I[idx, idx] = p[t] * D[t] / S + np.diag((1 - p[t]) * D[t] / lam[t])
        I[T * Z + t, T * Z + t] = D[t] * S / (p[t] * (1 - p[t]))
    return I


def negLbar_per_period(th):
    """-E l(theta) por periodo (constantes omitidas)."""
    lam, p = unpack(th)
    v = 0.0
    for t in range(T):
        S = lam[t].sum(); S0 = lam0[t].sum()
        v += D[t] * S - p0[t] * S0 * D[t] * np.log(p[t] * S)
        v -= np.sum((1 - p0[t]) * lam0[t] * D[t] * np.log((1 - p[t]) * lam[t]))
    return v


def solve(aN_over_N):
    f = lambda th: negLbar_per_period(th) + 0.5 * aN_over_N * th @ Q @ th
    bnds = [(1e-6, None)] * (T * Z) + [(1e-6, 1 - 1e-6)] * T
    r = minimize(f, th0, method="L-BFGS-B", bounds=bnds,
                 options={"ftol": 1e-15, "gtol": 1e-13, "maxiter": 20000})
    return r.x


out = {}
I0 = fisher(th0)
alvo = -np.linalg.solve(I0, Q @ th0)
print("alvo -I^-1 Q th0 =", np.round(alvo, 3), " max|alvo| =", round(float(np.max(np.abs(alvo))), 3))
linhas = []
for N in [1e2, 1e4, 1e6, 1e8, 1e10, 1e12]:
    aN = N ** 0.75
    th = solve(aN / N)
    escal = (N / aN) * (th - th0)
    err = np.max(np.abs(escal - alvo))
    linhas.append({"N": N, "a_N": aN, "max_abs_dif": float(err),
                   "rel": float(err / np.max(np.abs(alvo)))})
    print(f"N={N:.0e} a_N=N^0.75  max|(N/a_N)(th-th0) - (-I^-1 Q th0)| = {err:.3e}"
          f"  (relativo {err/np.max(np.abs(alvo)):.3e})")
out["rodape_intermediario"] = linhas

a = 1.0
Ia = I0 + a * Q
sand = np.linalg.solve(Ia, I0) @ np.linalg.inv(Ia)
dif = float(np.max(np.abs(sand - np.linalg.inv(Ia))))
print(f"Q th0 = 0 (caso hipotetico): max|sanduiche - (I+aQ)^-1| = {dif:.3e} (nao zero)")
out["sanduiche_vs_Hinv_max_abs_dif"] = dif

# termos cruzados de Sigma_a no alvo theta*_a (a=1)
ths = solve(a)
lam_s, p_s = unpack(ths)
cruz = []
for t in range(T):
    S0 = lam0[t].sum(); Ss = lam_s[t].sum()
    for j in range(Z):
        c = p0[t] * S0 * D[t] / (Ss * p_s[t]) - (1 - p0[t]) * lam0[t, j] * D[t] / (lam_s[t, j] * (1 - p_s[t]))
        cruz.append(float(c))
print("Cov(score_lambda, score_p) em theta*_a:", np.round(cruz, 4))
out["cruzados_Sigma_a"] = cruz

with open("resultados_checa_teoria.json", "w") as fh:
    json.dump(out, fh, indent=2)
