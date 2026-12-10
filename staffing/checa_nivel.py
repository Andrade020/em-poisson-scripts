"""Checa a identidade do nivel do estimador penalizado (rodada 1 de pareceres):
no otimo interior, sum_{r,w} N_w D lam_rw = M0.. + M1... - omega * sum (diferencas)^2."""
import json
import numpy as np
import rio_v2_exp as X

P = X.preparar()
iu, ju = np.nonzero(np.triu(P["A"]))
out = {}
for modo, om in [("ambos", 1000.0), ("tempo", 10000.0)]:
    for c in range(3):
        lam = X.penalizado(P["M1"][c], P["M0"][c], P["N"], om, P["A"], modo=modo)
        esq = float((P["N"][None, :] * 0.5 * lam).sum())
        pen = 0.0
        if modo in ("espaco", "ambos"):
            pen += ((lam[iu] - lam[ju]) ** 2).sum()
        if modo in ("tempo", "ambos"):
            pen += ((lam - np.roll(lam, -1, axis=1)) ** 2).sum()
        dir_ = float(P["M0"][c].sum() + P["M1"][c].sum() - om * pen)
        out[f"{modo}|{om}|c{c}"] = dict(soma_N_D_lam=esq, M_menos_pen=dir_, rel=abs(esq - dir_) / dir_,
                                        encolhimento_pct=100 * (1 - esq / (P["M0"][c].sum() + P["M1"][c].sum())),
                                        frac_no_piso=float((lam <= 1.01e-6).mean()))
        print(f"{modo} om={om} c={c}: {out[f'{modo}|{om}|c{c}']}")
json.dump(out, open("resultados_checa_nivel.json", "w"), indent=2)
