"""Experimento operacional (SAMU-Rio), versao revista apos a rodada 2 de pareceres.

Uso: python rio_v2_exp.py [etapa ...]   etapas: suav principal sens delta cenarios
Saidas: resultados_rio_v2_<etapa>.json.

Estimativas de demanda (taxas por hora, somadas as prioridades):
  D  so chamadas localizadas
  G  D * 1/(1 - p_bar), fator global unico
  C  MLE do modelo: localizadas / (1 - p_hat[c, w]), p_hat com denominadores do arquivo de eventos
  P  sem local alocadas pela populacao residencial (plug-in)
  B  linha de base simples: total semanal de cada regiao (C) x perfil semanal da cidade
  S  estimador penalizado na escala log (fusao entre regioes vizinhas e/ou meias horas
     adjacentes), que preserva o total de cada prioridade; peso escolhido em validacao
     dentro de 2016 (jan-set ajuste, out-dez validacao), avaliado uma unica vez em 2017.
Regra de dimensionamento: por base (MOL + Erlang B, beta); a fronteira varia beta.
"""
import json
import sys
import time
import numpy as np
from scipy.optimize import minimize

import rio_v2_dados as rd
from rio_v2_fila import plano, plano_turnos, Rede, simular, repartir

SEED = 20261210
TAU, BETA = 1.0, 0.05
SEMANAS = 30
NSEM = 5
ARESTA_MAX_KM = 15.0
OMEGAS = [0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
MODOS = ["tempo", "espaco", "ambos"]
ZONA_OESTE_LON = -43.40
FIM_TREINO, FIM_2016 = 274, 366          # 1 out 2016, 1 jan 2017 (indices de dia)
PISO = 1e-3                               # piso comum (chamadas/h) para o desvio de previsao


def salvar(nome, obj):
    json.dump(obj, open(f"resultados_rio_v2_{nome}.json", "w"), indent=2)


def preparar():
    ev = rd.eventos()
    blat, blon = rd.bases()
    R = len(blat)
    N = rd.info_N()
    M1 = rd.contagens(ev, R)
    M0 = rd.sem_local()
    phat = M0 / (M0 + M1.sum(1))                     # denominadores do arquivo de eventos
    pbar = M0.sum() / (M0.sum() + M1.sum())
    A = rd.vizinhos(R)
    for a in range(R):
        for b in range(R):
            if A[a, b] and rd.dist_km(blat[a], blon[a], blat[b], blon[b]) > ARESTA_MAX_KM:
                A[a, b] = False
    pop = rd.populacao_por_regiao(R)
    return dict(ev=ev, R=R, N=N, M1=M1, M0=M0, phat=phat, pbar=pbar, A=A, pop=pop,
                blat=blat, blon=blon)


def rede_de(P, mascara=None):
    e = P["ev"] if mascara is None else P["ev"][mascara]
    return Rede(e.lat.to_numpy(), e.lon.to_numpy(), e.r.to_numpy(), P["blat"], P["blon"],
                rd.dist_km, seed=SEED)


def taxas(M1, M0, N, phat, pbar, pop, metodo):
    base = M1 / (N * rd.DT)
    if metodo == "D":
        return base.sum(0)
    if metodo == "G":
        return base.sum(0) / (1 - pbar)
    if metodo == "C":
        return (base / (1 - phat[:, None, :])).sum(0)
    if metodo == "P":
        pi = pop / pop.sum()
        return base.sum(0) + pi[:, None] * (M0 / (N * rd.DT)).sum(0)[None, :]
    raise ValueError(metodo)


def penalizado_taxa(M1c, N, pc, omega, A, modo):
    """Penalidade quadratica sobre as TAXAS (como no artigo anterior), uma prioridade:
    min sum N D (1-p) lambda - M1 log lambda + omega/2 sum (lambda_i - lambda_j)^2, lambda >= 1e-6."""
    R, W = M1c.shape
    expo = (N * rd.DT * (1 - pc))[None, :] * np.ones((R, 1))
    ii, jj = np.nonzero(np.triu(A))

    def f(x):
        lam = x.reshape(R, W)
        val = (expo * lam).sum() - (M1c * np.log(lam)).sum()
        g = expo - M1c / lam
        if modo in ("espaco", "ambos"):
            d = lam[ii] - lam[jj]
            val += 0.5 * omega * (d ** 2).sum()
            gs = np.zeros_like(lam)
            np.add.at(gs, ii, d); np.add.at(gs, jj, -d)
            g += omega * gs
        if modo in ("tempo", "ambos"):
            d = lam - np.roll(lam, -1, axis=1)
            val += 0.5 * omega * (d ** 2).sum()
            g += omega * (d - np.roll(d, 1, axis=1))
        return val, g.ravel()

    x0 = np.maximum((M1c + 0.5) / expo, 1e-6).ravel()
    r = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=[(1e-6, None)] * x0.size,
                 options=dict(maxiter=20000, maxfun=50000, ftol=1e-14, gtol=1e-8))
    if not r.success:
        print(f"  AVISO L-BFGS-B taxa ({modo}, omega={omega}): {r.message}", flush=True)
    return r.x.reshape(R, W)


def linha_base(lamC_c):
    """B: por prioridade, total semanal de cada regiao x perfil semanal da cidade."""
    tot_r = lamC_c.sum(2, keepdims=True)                     # (C, R, 1)
    perfil = lamC_c.sum(1, keepdims=True)                    # (C, 1, W)
    perfil = perfil / np.maximum(perfil.sum(2, keepdims=True), 1e-12)
    return tot_r * perfil


def penalizado_log(M1c, N, pc, omega, A, modo):
    """S, uma prioridade: min sum N D (1-p) e^eta - M1 eta + omega/2 eta' L eta.
    Convexo; no otimo, sum N D (1-p) lambda = sum M1 (o Laplaciano soma zero)."""
    R, W = M1c.shape
    expo = (N * rd.DT * (1 - pc))[None, :] * np.ones((R, 1))
    ii, jj = np.nonzero(np.triu(A))

    def f(x):
        eta = x.reshape(R, W)
        el = np.exp(eta)
        val = (expo * el).sum() - (M1c * eta).sum()
        g = expo * el - M1c
        if omega > 0 and modo in ("espaco", "ambos"):
            d = eta[ii] - eta[jj]
            val += 0.5 * omega * (d ** 2).sum()
            gs = np.zeros_like(eta)
            np.add.at(gs, ii, d); np.add.at(gs, jj, -d)
            g += omega * gs
        if omega > 0 and modo in ("tempo", "ambos"):
            d = eta - np.roll(eta, -1, axis=1)
            val += 0.5 * omega * (d ** 2).sum()
            g += omega * (d - np.roll(d, 1, axis=1))
        return val, g.ravel()

    x0 = np.log((M1c + 0.5) / expo).ravel()
    if omega == 0:
        return np.maximum(M1c / expo, 0.0)
    r = minimize(f, x0, jac=True, method="L-BFGS-B",
                 options=dict(maxiter=20000, maxfun=50000, ftol=1e-14, gtol=1e-8))
    if not r.success:
        print(f"  AVISO L-BFGS-B ({modo}, omega={omega}): {r.message}", flush=True)
    return np.exp(r.x.reshape(R, W))


def desvio(lam_c, M1_te, N_te, phat):
    """Desvio de Poisson das localizadas de teste; previsao com piso comum PISO."""
    mu = N_te * rd.DT * (1 - phat)[:, None, :] * np.maximum(lam_c, PISO)
    y = M1_te
    return float(2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y - mu)).sum())


def etapa_suav(P):
    """Suavizacao avaliada so com chamadas localizadas (datadas): a pergunta e o ruido de
    amostragem, nao a falta de local, e assim nenhuma fracao de faltantes estimada com dados
    de teste entra no exercicio. Ajuste jan-set/2016, validacao out-dez/2016, teste em 2017
    (dias 366-730; o dia parcial de 2018 fica de fora)."""
    ev = P["ev"]
    tr = ev.dia < FIM_TREINO
    va = (ev.dia >= FIM_TREINO) & (ev.dia < FIM_2016)
    t16 = ev.dia < FIM_2016
    te = (ev.dia >= FIM_2016) & (ev.dia < 731)
    Ntr, Nva, N16, Nte = (rd.exposicao(ev.dia[m]) for m in (tr, va, t16, te))
    M1tr, M1va, M116, M1te = (rd.contagens(ev, P["R"], m) for m in (tr, va, t16, te))
    ph = np.zeros_like(P["phat"])                       # taxas de chamadas localizadas
    res = {"omegas": OMEGAS, "modos": MODOS, "desvio_validacao": {}}
    Ltr = M1tr / (Ntr * rd.DT)
    res["desvio_validacao"]["C"] = desvio(Ltr, M1va, Nva, ph)
    res["desvio_validacao"]["B"] = desvio(linha_base(Ltr), M1va, Nva, ph)
    for modo in MODOS:
        for om in OMEGAS[1:]:
            S = np.stack([penalizado_log(M1tr[c], Ntr, ph[c], om, P["A"], modo) for c in range(rd.C)])
            res["desvio_validacao"][f"{modo}|{om}"] = desvio(S, M1va, Nva, ph)
            print(f"valid {modo:6s} omega={om:6.1f} desvio={res['desvio_validacao'][f'{modo}|{om}']:.1f}", flush=True)
    cand = {k: v for k, v in res["desvio_validacao"].items() if "|" in k}
    melhor = min(cand, key=cand.get)
    modo_s, om_s = melhor.split("|")[0], float(melhor.split("|")[1])
    res["escolha"] = dict(modo=modo_s, omega=om_s)
    L16 = M116 / (N16 * rd.DT)
    B16 = linha_base(L16)
    S16 = np.stack([penalizado_log(M116[c], N16, ph[c], om_s, P["A"], modo_s) for c in range(rd.C)])
    res["desvio_teste"] = {k: desvio(v, M1te, Nte, ph) for k, v in (("C", L16), ("B", B16), ("S", S16))}
    for piso in [1e-4, 1e-2]:
        mu = lambda l: Nte * rd.DT * np.maximum(l, piso)
        res[f"desvio_teste_piso_{piso}"] = {
            k: float(2 * (np.where(M1te > 0, M1te * np.log(np.where(M1te > 0, M1te, 1) / mu(v)), 0)
                          - (M1te - mu(v))).sum()) for k, v in (("C", L16), ("B", B16), ("S", S16))}
    print("teste 2017:", res["desvio_teste"], flush=True)
    verdade = (M1te / (Nte * rd.DT)).sum(0)
    lam = {"C": L16.sum(0), "B": B16.sum(0), "S": S16.sum(0)}
    res["nivel"] = {k: float(v.sum() * 0.5) for k, v in lam.items()}
    res["nivel"]["verdade_2017"] = float(verdade.sum() * 0.5)
    rede = rede_de(P, t16)
    out = {}
    for beta in [0.05, 0.30]:
        for m in "CBS":
            c = plano(lam[m], TAU, beta)
            out[f"beta={beta}|{m}"] = [resumo(c, simular(verdade, c, rede, TAU, semanas=SEMANAS, seed=SEED + s_))
                                       for s_ in range(5)]
            print("suav", beta, m, round(np.mean([x["frac_ate_15min"] for x in out[f"beta={beta}|{m}"]]), 4), flush=True)
    res["sim"] = out
    salvar("suav", res)


def dispersao(P):
    """Sobredispersao das localizadas: contagens diarias por regiao e dia-tipo (2016-2017).
    k_gama por momentos agregados: var = m + m^2/k."""
    ev = P["ev"]
    Y = np.zeros((P["R"], 731))
    e = ev[ev.dia < 731]
    np.add.at(Y, (e.r.to_numpy(), e.dia.to_numpy()), 1)
    g = np.arange(731) % 7
    num = den = 0.0
    razoes = []
    for r in range(P["R"]):
        for gg in range(7):
            y = Y[r, g == gg]
            m, v = y.mean(), y.var(ddof=1)
            razoes.append(v / m if m > 0 else np.nan)
            num += v - m
            den += m ** 2
    out = dict(razao_var_media_mediana=float(np.nanmedian(razoes)),
               razao_var_media_p90=float(np.nanquantile(razoes, 0.9)),
               k_gama=float(den / num) if num > 0 else float("inf"))
    salvar("dispersao", out)
    return out


def resumo(c, r):
    return dict(horas=float(c.sum() * 0.5), pico=int(c.sum(0).max()), **r)


def main(etapas):
    t0 = time.time()
    P = preparar()
    rede = rede_de(P)
    args = (P["M1"], P["M0"], P["N"], P["phat"], P["pbar"], P["pop"])
    lam = {m: taxas(*args, m) for m in "DGCP"}
    print(f"dados: R={P['R']}, p_bar={P['pbar']:.4f}, viagem propria media={rede.viagem_propria_media_h*60:.2f} min, "
          f"nivel C={lam['C'].sum()*0.5:.1f}", flush=True)
    def sim(verdade, c, **kw):
        """Media sobre NSEM sementes (ou uma semente, se dada)."""
        tau = kw.pop("tau", TAU)
        if "seed" in kw:
            return simular(verdade, c, rede, tau, semanas=SEMANAS, **kw)
        runs = [simular(verdade, c, rede, tau, semanas=SEMANAS, seed=SEED + s_, **kw) for s_ in range(NSEM)]
        out = {}
        for k in runs[0]:
            if k == "frac_regiao":
                out[k] = np.nanmean(np.array([r_[k] for r_ in runs], float), axis=0).tolist()
            elif k == "pior_regiao":
                out[k] = [r_[k] for r_ in runs]
            else:
                out[k] = float(np.mean([r_[k] for r_ in runs]))
        out["sd_frac_ate_15min"] = float(np.std([r_["frac_ate_15min"] for r_ in runs], ddof=1))
        out["sd_pior_regiao_frac_ate_15min"] = float(np.std([r_["pior_regiao_frac_ate_15min"] for r_ in runs], ddof=1))
        return out

    if "disp" in etapas:
        print("dispersao", dispersao(P), flush=True)

    if "suav" in etapas:
        etapa_suav(P)

    if "principal" in etapas:
        out = {"nivel": {m: float(lam[m].sum() * 0.5) for m in lam}}
        pl = {m: plano(lam[m], TAU, BETA) for m in "DGCP"}
        pl["D_turnos"], pl["C_turnos"] = plano_turnos(pl["D"]), plano_turnos(pl["C"])
        out["por_base"] = {}
        for m, c in pl.items():
            out["por_base"][m] = resumo(c, sim(lam["C"], c))
            print("por base", m, {k: round(v, 4) if isinstance(v, float) else v for k, v in out["por_base"][m].items()}, flush=True)
        out["por_base_reps"] = {m: [sim(lam["C"], pl[m], seed=SEED + s)["frac_ate_15min"] for s in range(1, 6)] for m in "DC"}
        # noite x dia
        T = 48
        noite, dia = np.r_[0:12], np.r_[16:40]
        idx = lambda h: np.concatenate([g * T + h for g in range(7)])
        hD, hC = pl["D"].sum(0), pl["C"].sum(0)
        out["deficit_rel_noite"] = float(1 - hD[idx(noite)].sum() / hC[idx(noite)].sum())
        out["deficit_rel_dia"] = float(1 - hD[idx(dia)].sum() / hC[idx(dia)].sum())
        out["parcela_do_deficit_na_noite"] = float((hC - hD)[idx(noite)].sum() / (hC - hD).sum())
        M0w, M1w = P["M0"].sum(0), P["M1"].sum((0, 1))
        out["p_noite_chamadas"] = float(M0w[idx(noite)].sum() / (M0w + M1w)[idx(noite)].sum())
        out["p_dia_chamadas"] = float(M0w[idx(dia)].sum() / (M0w + M1w)[idx(dia)].sum())
        defr = 1 - pl["D"].sum(1) / pl["C"].sum(1)
        out["deficit_regiao_min"], out["deficit_regiao_max"] = float(defr.min()), float(defr.max())
        np.savez("rio_v2_planos.npz", **pl)
        salvar("principal", out)

    if "sens" in etapas:
        out = {}
        for tau in [0.75, 1.0, 1.5, 2.0, 3.0]:
            for m in "DC":
                c = plano(lam[m], tau, BETA)
                out[f"tau={tau}|{m}"] = resumo(c, sim(lam["C"], c, tau=tau))
            print("tau", tau, flush=True)
        for dist in ["lognorm", "det"]:
            for m in "DC":
                c = plano(lam[m], TAU, BETA, dist=dist)
                out[f"dist={dist}|{m}"] = resumo(c, sim(lam["C"], c, dist=dist))
        for beta in [0.01, 0.10]:
            for m in "DC":
                c = plano(lam[m], TAU, beta)
                out[f"beta={beta}|{m}"] = resumo(c, sim(lam["C"], c))
        for m in "DC":
            c = plano(lam[m], TAU, BETA, regra="psa")
            out[f"regra=psa|{m}"] = resumo(c, sim(lam["C"], c))
            c = plano(lam[m], TAU, BETA)
            out[f"poisson_gama|{m}"] = resumo(c, sim(lam["C"], c, k_gama=11.1))
        salvar("sens", out)

    if "delta" in etapas:
        out = {}
        ds = [0.0, 0.5, 1.0]
        for dp in ds:
            lp = lam["D"] + dp * (lam["C"] - lam["D"])
            cb = plano(lp, TAU, BETA)
            for dv in ds:
                lv = lam["D"] + dv * (lam["C"] - lam["D"])
                out[f"por_base|plano={dp}|verdade={dv}"] = resumo(cb, sim(lv, cb))
            print("delta plano", dp, flush=True)
        salvar("delta", out)

    if "pares" in etapas or "pares_tau2" in etapas:
        # orcamentos iguais: para cada plano D, procura o beta de C com as mesmas horas
        tp = 2.0 if "pares_tau2" in etapas else TAU
        out = {}
        for bD in [0.05, 0.10, 0.20, 0.30]:
            cD = plano(lam["D"], tp, bD)
            hD = cD.sum() * 0.5
            lo, hi = bD, 0.95
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                if plano(lam["C"], tp, mid).sum() * 0.5 > hD:
                    lo = mid
                else:
                    hi = mid
            cands = [(abs(plano(lam["C"], tp, b).sum() * 0.5 - hD), b) for b in (lo, hi)]
            bC = min(cands)[1]
            cC = plano(lam["C"], tp, bC)
            out[f"bD={bD}"] = dict(beta_C=bC,
                                   D=[resumo(cD, sim(lam["C"], cD, seed=SEED + s_, tau=tp)) for s_ in range(5)],
                                   C=[resumo(cC, sim(lam["C"], cC, seed=SEED + s_, tau=tp)) for s_ in range(5)])
            print("pares", bD, round(bC, 4), hD, cC.sum() * 0.5,
                  round(np.mean([x["frac_ate_15min"] for x in out[f"bD={bD}"]["D"]]), 4),
                  round(np.mean([x["frac_ate_15min"] for x in out[f"bD={bD}"]["C"]]), 4), flush=True)
        salvar("pares_tau2" if tp != TAU else "pares", out)

    if "apertado" in etapas:
        # delta, MNAR (com plano-oraculo) e P na meta apertada beta = 0.30
        b = 0.30
        out = {}
        for dp in [0.0, 0.5, 1.0]:
            lp = lam["D"] + dp * (lam["C"] - lam["D"])
            cb = plano(lp, TAU, b)
            for dv in [0.0, 0.5, 1.0]:
                lv = lam["D"] + dv * (lam["C"] - lam["D"])
                out[f"delta|plano={dp}|verdade={dv}"] = resumo(cb, sim(lv, cb))
        oeste = P["blon"] < ZONA_OESTE_LON
        base = P["M1"] / (P["N"] * rd.DT)
        m0 = P["M0"] / (P["N"] * rd.DT)

        def verdade_odds(o):
            peso = base * o[None, :, None]
            aloc = peso / np.maximum(peso.sum(1, keepdims=True), 1e-12)
            return (base + aloc * m0[:, None, :]).sum(0)

        pls = {m: plano(lam[m], TAU, b) for m in "DCP"}
        for kk in [3.0, 5.0]:
            v = verdade_odds(np.where(oeste, kk, 1.0))
            pls["oraculo"] = plano(v, TAU, b)
            for m in ["D", "C", "P", "oraculo"]:
                out[f"oeste_k={kk}|{m}"] = resumo(pls[m], sim(v, pls[m]))
        dmed = np.array([np.median(P["ev"].dist[P["ev"].r == r]) for r in range(P["R"])])
        peri = dmed >= np.quantile(dmed, 2 / 3)
        v = verdade_odds(np.where(peri, 5.0, 1.0))
        pls["oraculo"] = plano(v, TAU, b)
        for m in ["D", "C", "P", "oraculo"]:
            out[f"periferia_k=5.0|{m}"] = resumo(pls[m], sim(v, pls[m]))
        for m in "DCP":
            out[f"base|{m}"] = resumo(pls[m], sim(lam["C"], pls[m]))
        salvar("apertado", out)
        print("apertado ok", flush=True)

    if "fronteira" in etapas or "fronteira_tau2" in etapas:
        tf = 2.0 if "fronteira_tau2" in etapas else TAU
        out = {}
        for beta in [0.01, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70]:
            for m in "DC":
                c = plano(lam[m], tf, beta)
                out[f"beta={beta}|{m}"] = resumo(c, sim(lam["C"], c, tau=tf))
            print("beta", beta, out[f"beta={beta}|D"]["pico"], out[f"beta={beta}|C"]["pico"],
                  round(out[f"beta={beta}|D"]["frac_ate_15min"], 4), round(out[f"beta={beta}|C"]["frac_ate_15min"], 4), flush=True)
        salvar("fronteira_tau2" if tf != TAU else "fronteira", out)

    if "viagem" in etapas:
        # sensibilidade da cobertura a velocidade (global e noturna), metas apertadas
        out = {}
        for b in [0.20, 0.30]:
            pl2 = {m: plano(lam[m], TAU, b) for m in "DC"}
            for rot, kw in [("base", {}), ("vel20", dict(fator_vel=20 / 30)), ("vel40", dict(fator_vel=40 / 30)),
                            ("noite1.5", dict(fator_noite=1.5))]:
                for m in "DC":
                    out[f"beta={b}|{rot}|{m}"] = resumo(pl2[m], sim(lam["C"], pl2[m], **kw))
            print("viagem", b, flush=True)
        salvar("viagem", out)

    if "delta_fino" in etapas:
        out = {}
        b = 0.30
        for d in [0.0, 0.25, 0.5, 0.75, 1.0]:
            lv = lam["D"] + d * (lam["C"] - lam["D"])
            cp = plano(lv, TAU, b)
            out[f"delta={d}|plano_certo"] = resumo(cp, sim(lv, cp))
            for m, lp in [("D", lam["D"]), ("C", lam["C"])]:
                cm = plano(lp, TAU, b)
                out[f"delta={d}|plano_{m}"] = resumo(cm, sim(lv, cm))
        salvar("delta_fino", out)

    if "turnos30" in etapas:
        out = {}
        for m in "DC":
            c = plano_turnos(plano(lam[m], TAU, 0.30))
            out[m] = resumo(c, sim(lam["C"], c))
        salvar("turnos30", out)

    if "prioridade_agrupada" in etapas:
        # correcao com p_hat comum as prioridades (so por janela): sensibilidade a codificacao
        M0w = P["M0"].sum(0)
        M1w = P["M1"].sum((0, 1))
        pw = M0w / (M0w + M1w)
        lamCp = (P["M1"].sum(0) / (P["N"] * rd.DT)) / (1 - pw)[None, :]
        out = {}
        for b in [0.05, 0.30]:
            c1, c2 = plano(lam["C"], TAU, b), plano(lamCp, TAU, b)
            out[f"beta={b}"] = dict(horas_C=float(c1.sum() * 0.5), horas_Cagrup=float(c2.sum() * 0.5),
                                    pico_C=int(c1.sum(0).max()), pico_Cagrup=int(c2.sum(0).max()))
        out["max_dif_rel_taxa"] = float(np.abs(lamCp.sum() / lam["C"].sum() - 1))
        salvar("prioridade_agrupada", out)

    if "r9" in etapas:
        b = 0.30
        out = {}
        oeste = P["blon"] < ZONA_OESTE_LON
        dmed = np.array([np.median(P["ev"].dist[P["ev"].r == r]) for r in range(P["R"])])
        peri = dmed >= np.quantile(dmed, 2 / 3)
        base = P["M1"] / (P["N"] * rd.DT)
        m0 = P["M0"] / (P["N"] * rd.DT)

        def verdade_odds(o):
            peso = base * o[None, :, None]
            aloc = peso / np.maximum(peso.sum(1, keepdims=True), 1e-12)
            return (base + aloc * m0[:, None, :]).sum(0)

        cenas = {"base": lam["C"], "oeste5": verdade_odds(np.where(oeste, 5.0, 1.0)),
                 "periferia5": verdade_odds(np.where(peri, 5.0, 1.0))}
        estim = {"D": lam["D"], "C": lam["C"], "P": lam["P"]}
        for nome, v in cenas.items():
            corac = plano(v, TAU, b)
            frota = corac.sum(0)                       # ambulancias por meia hora
            h_alvo = corac.sum() * 0.5
            for m, lm in list(estim.items()) + [("verdade", v)]:
                c = repartir(frota, lm, TAU)
                out[f"frota_fixa|{nome}|{m}"] = resumo(c, sim(v, c))
            if nome != "base":
                out[f"horas_mnar|{nome}|verdade"] = resumo(corac, sim(v, corac))
                for m, lm in estim.items():
                    lo, hi = 0.005, 0.95
                    for _ in range(30):
                        mid = 0.5 * (lo + hi)
                        if plano(lm, TAU, mid).sum() * 0.5 > h_alvo:
                            lo = mid
                        else:
                            hi = mid
                    bm = min((abs(plano(lm, TAU, x).sum() * 0.5 - h_alvo), x) for x in (lo, hi))[1]
                    c = plano(lm, TAU, bm)
                    out[f"horas_mnar|{nome}|{m}"] = dict(beta=bm, **resumo(c, sim(v, c)))
            print("r9 cenario", nome, flush=True)
        # sensibilidade dupla de despacho (localizadas dL, sem local dU), planos D e C fixos
        pls = {m: plano(lam[m], TAU, b) for m in "DC"}
        for dL in [0.7, 0.85, 1.0]:
            for dU in [0.0, 0.5, 1.0]:
                v = dL * lam["D"] + dU * (lam["C"] - lam["D"])
                for m in "DC":
                    out[f"despacho2|dL={dL}|dU={dU}|{m}"] = resumo(pls[m], sim(v, pls[m]))
        # viagem de volta
        for bb in [0.20, 0.30]:
            for m in "DC":
                c = plano(lam[m], TAU, bb)
                out[f"retorno|beta={bb}|{m}"] = resumo(c, sim(lam["C"], c, retorno=True))
        salvar("r9", out)
        print("r9 ok", flush=True)

    if "r9b" in etapas:
        out = {}
        for bb in [0.05, 0.20, 0.30]:
            for m in "DGC":
                c0 = plano(lam[m], TAU, bb)
                out[f"perbase|beta={bb}|{m}"] = resumo(c0, sim(lam["C"], c0))
                c = repartir(c0.sum(0), lam[m], TAU)
                out[f"proporcional|beta={bb}|{m}"] = resumo(c, sim(lam["C"], c))
        for bb in [0.20, 0.30]:
            for m in "DC":
                c0 = plano(lam[m], 2.0, bb)
                out[f"perbase_tau2|beta={bb}|{m}"] = resumo(c0, sim(lam["C"], c0, tau=2.0))
                c = repartir(c0.sum(0), lam[m], 2.0)
                out[f"proporcional_tau2|beta={bb}|{m}"] = resumo(c, sim(lam["C"], c, tau=2.0))
        salvar("r9b", out)
        print("r9b ok", flush=True)

    if "r10" in etapas:
        out = {}
        oeste = P["blon"] < ZONA_OESTE_LON
        base = P["M1"] / (P["N"] * rd.DT)
        m0 = P["M0"] / (P["N"] * rd.DT)

        def verdade_odds(o):
            peso = base * o[None, :, None]
            aloc = peso / np.maximum(peso.sum(1, keepdims=True), 1e-12)
            return (base + aloc * m0[:, None, :]).sum(0)

        dmed = np.array([np.median(P["ev"].dist[P["ev"].r == r]) for r in range(P["R"])])
        peri = dmed >= np.quantile(dmed, 2 / 3)
        # 1. reparticao proporcional com piso de uma ambulancia por regiao com demanda
        for tf in [1.0, 2.0]:
            for bb in [0.20, 0.30]:
                for m in "DC":
                    c0 = plano(lam[m], tf, bb)
                    c = repartir(c0.sum(0), lam[m], tf, piso=1)
                    out[f"piso|tau={tf}|beta={bb}|{m}"] = resumo(c, sim(lam["C"], c, tau=tf))
        cenas = {"base": lam["C"], "oeste5": verdade_odds(np.where(oeste, 5.0, 1.0)),
                 "periferia5": verdade_odds(np.where(peri, 5.0, 1.0))}
        for nome, v in cenas.items():
            frota = plano(v, TAU, 0.30).sum(0)
            for m, lm in [("D", lam["D"]), ("C", lam["C"]), ("P", lam["P"]), ("verdade", v)]:
                c = repartir(frota, lm, TAU, piso=1)
                out[f"frota_fixa_piso|{nome}|{m}"] = resumo(c, sim(v, c))
        print("r10 piso ok", flush=True)
        # 2. cobertura que o planejador espera (sob D) e a que ocorre (sob C)
        for bb in [0.05, 0.30]:
            c = plano(lam["D"], TAU, bb)
            out[f"acreditada|beta={bb}|D_sob_D"] = resumo(c, sim(lam["D"], c))
        # 3. planos refeitos para a demanda de despacho de cada cenario (beta = 30%)
        hora = (np.arange(rd.W) % 48) / 2.0
        noite = hora < 6.0
        cen = {"dL=1|dU=0.5": (1.0, 0.5), "dL=0.85|dU=0.5": (0.85, 0.5), "dL=0.7|dU=0": (0.7, 0.0),
               "dL=1|dU=0.5noite,1dia": (1.0, np.where(noite, 0.5, 1.0))}
        for nome, (dl, du) in cen.items():
            v = dl * lam["D"] + du * (lam["C"] - lam["D"])
            for m, lm in [("D", lam["D"]), ("C", lam["C"]), ("refeito", v)]:
                c = plano(lm, TAU, 0.30)
                out[f"refeito|{nome}|{m}"] = resumo(c, sim(v, c))
        salvar("r10", out)
        print("r10 ok", flush=True)

    if "mascara" in etapas:
        # chamadas localizadas de 2016 com local conhecido; o local e apagado por um mecanismo
        # escolhido; planos D, C (com p estimado das proprias chamadas apagadas) e o plano com
        # todos os locais sao avaliados sob a demanda localizada de 2017.
        ev = P["ev"]
        t16 = (ev.dia < FIM_2016).to_numpy()
        te = ((ev.dia >= FIM_2016) & (ev.dia < 731)).to_numpy()
        e16 = ev[t16]
        N16, Nte = rd.exposicao(ev.dia[t16]), rd.exposicao(ev.dia[te])
        M1te = rd.contagens(ev, P["R"], te)
        L16 = rd.contagens(ev, P["R"], t16) / (N16 * rd.DT)
        ver17 = (M1te / (Nte * rd.DT)).sum(0)
        # 2017 reescalado ao total de 2016 de cada prioridade (separa o mascaramento da queda de 2016 para 2017)
        fat = L16.sum((1, 2)) / np.maximum((M1te / (Nte * rd.DT)).sum((1, 2)), 1e-12)
        ver17r = ((M1te / (Nte * rd.DT)) * fat[:, None, None]).sum(0)
        rede16 = rede_de(P, t16)
        cc, rr, ww = e16.c.to_numpy(), e16.r.to_numpy(), e16.w.to_numpy()
        p0 = np.clip(P["phat"][cc, ww], 1e-4, 1 - 1e-4)
        dmed = np.array([np.median(e16.dist[e16.r == r]) for r in range(P["R"])])
        ind = {"aleatorio": np.zeros(len(e16)),
               "longe_na_regiao": (e16.dist.to_numpy() > dmed[rr]).astype(float),
               "oeste": (P["blon"][rr] < ZONA_OESTE_LON).astype(float)}
        out = {}

        def sim17(v, c):
            return [resumo(c, simular(v, c, rede16, TAU, semanas=SEMANAS, seed=SEED + s_)) for s_ in range(2)]

        for bb in [0.05, 0.30]:
            c = plano(L16.sum(0), TAU, bb)
            out[f"beta={bb}|completo|2017"] = sim17(ver17, c)
            out[f"beta={bb}|completo|2017r"] = sim17(ver17r, c)
        for mec, x in ind.items():
            for k in range(5):
                rng = np.random.default_rng(1000 + k)
                lo = np.log(p0 / (1 - p0)) + np.log(5.0) * x
                some = rng.random(len(e16)) < 1 / (1 + np.exp(-lo))
                M1 = np.zeros((rd.C, P["R"], rd.W))
                np.add.at(M1, (cc[~some], rr[~some], ww[~some]), 1)
                M0 = np.zeros((rd.C, rd.W))
                np.add.at(M0, (cc[some], ww[some]), 1)
                ph = M0 / np.maximum(M0 + M1.sum(1), 1)
                b16 = M1 / (N16 * rd.DT)
                # janela sem chamada localizada: nada a reescalar (as sem local ficam de fora)
                fat_c = np.where(M1.sum(1) > 0, 1 / np.maximum(1 - ph, 1e-12), 0.0)
                est = {"D": b16.sum(0), "C": (b16 * fat_c[:, None, :]).sum(0)}
                out[f"perdidas|{mec}|{k}"] = float(M0[M1.sum(1) == 0].sum() / max(M0.sum(), 1))
                for bb in [0.05, 0.30]:
                    for m, lm in est.items():
                        c = plano(lm, TAU, bb)
                        out[f"beta={bb}|{mec}|{k}|{m}|2017"] = sim17(ver17, c)
                        out[f"beta={bb}|{mec}|{k}|{m}|2017r"] = sim17(ver17r, c)
                out[f"pmedio|{mec}|{k}"] = float(some.mean())
                print("mascara", mec, k, round(float(some.mean()), 3), flush=True)
        salvar("mascara", out)
        print("mascara ok", flush=True)

    if "r11" in etapas:
        out = {}
        T = 48
        noite, dia = np.r_[0:12], np.r_[16:40]
        idx = lambda h: np.concatenate([g * T + h for g in range(7)])
        # A. linha de base com beta = 20% (frota proxima da do servico)
        pl = {m: plano(lam[m], TAU, 0.20) for m in "DGCP"}
        pl["D_turnos"], pl["C_turnos"] = plano_turnos(pl["D"]), plano_turnos(pl["C"])
        for m, c in pl.items():
            out[f"base20|{m}"] = resumo(c, sim(lam["C"], c))
        hD, hC = pl["D"].sum(0), pl["C"].sum(0)
        out["base20|deficit_noite"] = float(1 - hD[idx(noite)].sum() / hC[idx(noite)].sum())
        out["base20|deficit_dia"] = float(1 - hD[idx(dia)].sum() / hC[idx(dia)].sum())
        for bb in [0.05, 0.20, 0.30]:
            for m in "DC":
                c = plano(lam[m], TAU, bb)
                pos = c[c > 0]
                out[f"uma|beta={bb}|{m}"] = float((pos == 1).mean())
        print("r11 base20 ok", flush=True)
        # B. robustez com beta = 20%
        for tau in [0.75, 1.5, 2.0, 3.0]:
            for m in "DC":
                c = plano(lam[m], tau, 0.20)
                out[f"sens20|tau={tau}|{m}"] = resumo(c, sim(lam["C"], c, tau=tau))
        for dist in ["lognorm", "det"]:
            for m in "DC":
                c = plano(lam[m], TAU, 0.20, dist=dist)
                out[f"sens20|dist={dist}|{m}"] = resumo(c, sim(lam["C"], c, dist=dist))
        for m in "DC":
            c = plano(lam[m], TAU, 0.20, regra="psa")
            out[f"sens20|regra=psa|{m}"] = resumo(c, sim(lam["C"], c))
            c = plano(lam[m], TAU, 0.20)
            out[f"sens20|poisson_gama|{m}"] = resumo(c, sim(lam["C"], c, k_gama=11.1))
        print("r11 sens20 ok", flush=True)
        # C. frota constante definida sem nenhuma estimativa, repartida por cada uma (com piso)
        oeste = P["blon"] < ZONA_OESTE_LON
        base = P["M1"] / (P["N"] * rd.DT)
        m0 = P["M0"] / (P["N"] * rd.DT)

        def verdade_odds(o):
            peso = base * o[None, :, None]
            aloc = peso / np.maximum(peso.sum(1, keepdims=True), 1e-12)
            return (base + aloc * m0[:, None, :]).sum(0)

        dmed = np.array([np.median(P["ev"].dist[P["ev"].r == r]) for r in range(P["R"])])
        peri = dmed >= np.quantile(dmed, 2 / 3)
        K = int(round(plano(lam["C"], TAU, 0.30).sum() * 0.5 / 168))
        out["plana|K"] = K
        cenas = {"base": lam["C"], "oeste5": verdade_odds(np.where(oeste, 5.0, 1.0)),
                 "periferia5": verdade_odds(np.where(peri, 5.0, 1.0))}
        for nome, v in cenas.items():
            for m, lm in [("D", lam["D"]), ("C", lam["C"]), ("P", lam["P"]), ("verdade", v)]:
                c = repartir(np.full(rd.W, K), lm, TAU, piso=1)
                out[f"plana|{nome}|{m}"] = resumo(c, sim(v, c))
        print("r11 plana ok", flush=True)
        # D. caso apertado: limiares, viagem e velocidade heterogenea por base
        for m in "DC":
            c = plano(lam[m], TAU, 0.30)
            out[f"apertado|{m}"] = resumo(c, sim(lam["C"], c))
            for k in range(2):
                fb = np.exp(np.random.default_rng(500 + k).normal(0.0, 0.3, P["R"]))
                out[f"hetero{k}|{m}"] = resumo(c, sim(lam["C"], c, fator_base=fb))
        salvar("r11", out)
        print("r11 ok", flush=True)

    if "mascara2" in etapas:
        # locais conhecidos (2016) apagados com a MESMA fracao media em todos os mecanismos;
        # cinco mascaras e cinco sementes de simulacao por mascara; referencia: 2017 localizado
        ev = P["ev"]
        t16 = (ev.dia < FIM_2016).to_numpy()
        te = ((ev.dia >= FIM_2016) & (ev.dia < 731)).to_numpy()
        e16 = ev[t16]
        N16, Nte = rd.exposicao(ev.dia[t16]), rd.exposicao(ev.dia[te])
        M1te = rd.contagens(ev, P["R"], te)
        L16 = rd.contagens(ev, P["R"], t16) / (N16 * rd.DT)
        L17 = M1te / (Nte * rd.DT)
        fat = L16.sum((1, 2)) / np.maximum(L17.sum((1, 2)), 1e-12)
        refs = {"2017r": (L17 * fat[:, None, None]).sum(0), "2017": L17.sum(0)}
        rede16 = rede_de(P, t16)
        cc, rr, ww = e16.c.to_numpy(), e16.r.to_numpy(), e16.w.to_numpy()
        p0 = np.clip(P["phat"][cc, ww], 1e-4, 1 - 1e-4)
        lo0 = np.log(p0 / (1 - p0))
        alvo = float(p0.mean())
        out = {"alvo": alvo}

        def calibra(x):
            a, b = -6.0, 6.0
            for _ in range(60):
                mid = 0.5 * (a + b)
                if (1 / (1 + np.exp(-(lo0 + x + mid)))).mean() > alvo:
                    b = mid
                else:
                    a = mid
            return 0.5 * (a + b)

        def sim17(v, c):
            return [resumo(c, simular(v, c, rede16, TAU, semanas=SEMANAS, seed=SEED + s_)) for s_ in range(NSEM)]

        for bb in [0.05, 0.30]:
            c = plano(L16.sum(0), TAU, bb)
            for rf, v in refs.items():
                out[f"beta={bb}|completo|{rf}"] = sim17(v, c)
        for mec in ["aleatorio", "regional", "oeste"]:
            for k in range(5):
                rng = np.random.default_rng(2000 + k)
                if mec == "aleatorio":
                    x = np.zeros(len(e16))
                elif mec == "regional":
                    # um terco das regioes, sorteado a cada mascara, com chance 5 vezes maior
                    sorte = rng.permutation(P["R"]) < P["R"] // 3
                    x = np.log(5.0) * sorte[rr]
                else:
                    x = np.log(5.0) * (P["blon"][rr] < ZONA_OESTE_LON)
                lo = lo0 + x + calibra(x)
                some = rng.random(len(e16)) < 1 / (1 + np.exp(-lo))
                M1 = np.zeros((rd.C, P["R"], rd.W))
                np.add.at(M1, (cc[~some], rr[~some], ww[~some]), 1)
                M0 = np.zeros((rd.C, rd.W))
                np.add.at(M0, (cc[some], ww[some]), 1)
                ph = M0 / np.maximum(M0 + M1.sum(1), 1)
                b16 = M1 / (N16 * rd.DT)
                fat_c = np.where(M1.sum(1) > 0, 1 / np.maximum(1 - ph, 1e-12), 0.0)
                est = {"D": b16.sum(0), "C": (b16 * fat_c[:, None, :]).sum(0)}
                out[f"perdidas|{mec}|{k}"] = float(M0[M1.sum(1) == 0].sum() / max(M0.sum(), 1))
                out[f"pmedio|{mec}|{k}"] = float(some.mean())
                for bb in [0.05, 0.30]:
                    for m, lm in est.items():
                        c = plano(lm, TAU, bb)
                        for rf, v in refs.items():
                            out[f"beta={bb}|{mec}|{k}|{m}|{rf}"] = sim17(v, c)
                print("mascara2", mec, k, round(float(some.mean()), 3), flush=True)
        salvar("mascara2", out)
        print("mascara2 ok", flush=True)

    if "r12" in etapas:
        out = {}
        # A. dimensionamento por meta de cobertura: o planejador escolhe o menor plano cuja
        # cobertura simulada SOB A SUA PROPRIA DEMANDA atinge a meta; avaliado sob C
        def cob(v, c, ns):
            return float(np.mean([simular(v, c, rede, TAU, semanas=SEMANAS, seed=SEED + s_)["frac_ate_15min"]
                                  for s_ in range(ns)]))
        for alvo_q in [0.80, 0.85, 0.90]:
            for m in "DC":
                lo, hi = 0.005, 0.70                      # cobertura cai com beta
                for _ in range(11):
                    mid = 0.5 * (lo + hi)
                    if cob(lam[m], plano(lam[m], TAU, mid), 2) >= alvo_q:
                        lo = mid
                    else:
                        hi = mid
                c = plano(lam[m], TAU, lo)
                out[f"meta={alvo_q}|{m}|propria"] = dict(beta=lo, **resumo(c, sim(lam[m], c)))
                out[f"meta={alvo_q}|{m}|sob_C"] = dict(beta=lo, **resumo(c, sim(lam["C"], c)))
                print("r12 meta", alvo_q, m, round(lo, 4), out[f"meta={alvo_q}|{m}|sob_C"]["horas"],
                      round(out[f"meta={alvo_q}|{m}|propria"]["frac_ate_15min"], 4),
                      round(out[f"meta={alvo_q}|{m}|sob_C"]["frac_ate_15min"], 4), flush=True)
        # B. velocidade por base cruzada com metade das sem local precisando de ambulancia
        v = lam["D"] + 0.5 * (lam["C"] - lam["D"])
        fb = np.exp(np.random.default_rng(500).normal(0.0, 0.3, P["R"]))
        for m in "DC":
            c = plano(lam[m], TAU, 0.30)
            out[f"hetero_delta|{m}"] = resumo(c, sim(v, c, fator_base=fb))
        # C. frota fixa por meia hora (com piso) com o orcamento de beta = 20%
        frota = plano(lam["C"], TAU, 0.20).sum(0)
        for m in "DCP":
            c = repartir(frota, lam[m], TAU, piso=1)
            out[f"frota_fixa_piso20|{m}"] = resumo(c, sim(lam["C"], c))
        # D. quanto as parcelas regionais da carga mudam entre D e C (mistura de prioridades
        # e convolucao da carga oferecida)
        from rio_v2_fila import carga_mol, SUB
        mD = carga_mol(lam["D"], TAU).reshape(P["R"], rd.W, SUB).mean(2)
        mC = carga_mol(lam["C"], TAU).reshape(P["R"], rd.W, SUB).mean(2)
        sD, sC = mD / mD.sum(0, keepdims=True), mC / mC.sum(0, keepdims=True)
        tv = 0.5 * np.abs(sD - sC).sum(0)
        out["tv_parcelas"] = dict(media=float(tv.mean()), max=float(tv.max()))
        print("r12 tv", out["tv_parcelas"], flush=True)
        # E. suavizador com penalidade sobre as taxas, escolhido como o de escala log
        ev = P["ev"]
        tr = ev.dia < FIM_TREINO
        va = (ev.dia >= FIM_TREINO) & (ev.dia < FIM_2016)
        t16 = ev.dia < FIM_2016
        te = (ev.dia >= FIM_2016) & (ev.dia < 731)
        Ntr, Nva, N16, Nte = (rd.exposicao(ev.dia[mm]) for mm in (tr, va, t16, te))
        M1tr, M1va, M116, M1te = (rd.contagens(ev, P["R"], mm) for mm in (tr, va, t16, te))
        ph = np.zeros_like(P["phat"])
        val = {}
        for modo in MODOS:
            for om in [1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7]:
                St = np.stack([penalizado_taxa(M1tr[c_], Ntr, ph[c_], om, P["A"], modo) for c_ in range(rd.C)])
                val[f"{modo}|{om}"] = desvio(St, M1va, Nva, ph)
                print(f"r12 taxa valid {modo} {om:g} {val[f'{modo}|{om}']:.1f}", flush=True)
        melhor = min(val, key=val.get)
        modo_s, om_s = melhor.split("|")[0], float(melhor.split("|")[1])
        S16 = np.stack([penalizado_taxa(M116[c_], N16, ph[c_], om_s, P["A"], modo_s) for c_ in range(rd.C)])
        expo16 = (N16 * rd.DT)[None, None, :]
        out["taxa"] = dict(validacao=val, escolha=dict(modo=modo_s, omega=om_s),
                           desvio_teste=desvio(S16, M1te, Nte, ph),
                           nivel_ajustado=float((expo16 * S16).sum()), nivel_observado=float(M116.sum()))
        verdade = (M1te / (Nte * rd.DT)).sum(0)
        rede16 = rede_de(P, t16)
        for bb in [0.05, 0.30]:
            c = plano(S16.sum(0), TAU, bb)
            out[f"taxa|beta={bb}"] = [resumo(c, simular(verdade, c, rede16, TAU, semanas=SEMANAS, seed=SEED + s_))
                                      for s_ in range(5)]
        salvar("r12", out)
        print("r12 ok", flush=True)

    if "r13" in etapas:
        # confirmacao da Tabela 6 com sementes separadas das usadas na busca (SEED+5 a SEED+9),
        # e avaliacao sob a demanda em que metade das sem local precisa de ambulancia
        r12 = json.load(open("resultados_rio_v2_r12.json", encoding="utf-8"))
        v_meio = lam["D"] + 0.5 * (lam["C"] - lam["D"])
        out = {}

        def sim_conf(verdade, c):
            runs = [simular(verdade, c, rede, TAU, semanas=SEMANAS, seed=SEED + 5 + s_) for s_ in range(NSEM)]
            return dict(frac_ate_15min=float(np.mean([r_["frac_ate_15min"] for r_ in runs])),
                        dp=float(np.std([r_["frac_ate_15min"] for r_ in runs], ddof=1)),
                        frac_regiao=np.mean([r_["frac_regiao"] for r_ in runs], axis=0).tolist())
        for alvo_q in [0.80, 0.85, 0.90]:
            for m in "DC":
                b_ = r12[f"meta={alvo_q}|{m}|propria"]["beta"]
                c = plano(lam[m], TAU, b_)
                out[f"meta={alvo_q}|{m}"] = dict(beta=b_, horas=float(c.sum() * 0.5), pico=int(c.sum(0).max()),
                                                 propria=sim_conf(lam[m], c), sob_C=sim_conf(lam["C"], c),
                                                 sob_meio=sim_conf(v_meio, c))
                print("r13", alvo_q, m, round(b_, 4), out[f"meta={alvo_q}|{m}"]["propria"]["frac_ate_15min"],
                      out[f"meta={alvo_q}|{m}"]["sob_C"]["frac_ate_15min"], flush=True)
        salvar("r13", out)
        print("r13 ok", flush=True)

    if "cenarios" in etapas:
        out = {}
        oeste = P["blon"] < ZONA_OESTE_LON
        out["n_regioes_oeste"] = int(oeste.sum())
        base = P["M1"] / (P["N"] * rd.DT)
        m0 = P["M0"] / (P["N"] * rd.DT)
        pls = {m: plano(lam[m], TAU, BETA) for m in "DCP"}

        def verdade_odds(o):
            peso = base * o[None, :, None]
            aloc = peso / np.maximum(peso.sum(1, keepdims=True), 1e-12)
            return (base + aloc * m0[:, None, :]).sum(0)

        out["checa_odds_um_igual_C"] = float(np.abs(verdade_odds(np.ones(P["R"])) - lam["C"]).max())
        # periferia: o terco de regioes com maior distancia mediana chamada-base
        dmed = np.array([np.median(P["ev"].dist[P["ev"].r == r]) for r in range(P["R"])])
        peri = dmed >= np.quantile(dmed, 2 / 3)
        out["n_regioes_periferia"] = int(peri.sum())
        out["regioes_oeste"] = np.flatnonzero(oeste).tolist()
        out["regioes_periferia"] = np.flatnonzero(peri).tolist()

        def parcela_faltante(v, grupo):
            """Fracao de chamadas sem local dentro e fora do grupo, no cenario v."""
            loc = (P["M1"] / (P["N"] * rd.DT)).sum(0)
            falt = v - loc
            dentro = falt[grupo].sum() / v[grupo].sum()
            fora = falt[~grupo].sum() / v[~grupo].sum()
            return float(dentro), float(fora)

        for k in [3.0, 5.0]:
            v = verdade_odds(np.where(peri, k, 1.0))
            out[f"parcela_periferia_k={k}"] = parcela_faltante(v, peri)
            pls["oraculo"] = plano(v, TAU, BETA)
            for m in ["D", "C", "P", "oraculo"]:
                out[f"periferia_k={k}|por_base|{m}"] = resumo(pls[m], sim(v, pls[m]))
        for k in [2.0, 3.0, 5.0]:
            v = verdade_odds(np.where(oeste, k, 1.0))
            out[f"parcela_oeste_k={k}"] = parcela_faltante(v, oeste)
            pls["oraculo"] = plano(v, TAU, BETA)
            for m in ["D", "C", "P", "oraculo"]:
                out[f"oeste_k={k}|por_base|{m}"] = resumo(pls[m], sim(v, pls[m]))
            print("oeste k", k, flush=True)
        out["parcela_base"] = parcela_faltante(lam["C"], oeste)
        aum = []
        for r in range(P["R"]):
            o = np.ones(P["R"]); o[r] = 3.0
            v = verdade_odds(o)
            aum.append(float((v[r] - lam["C"][r]).sum() / lam["C"][r].sum()))
        r = int(np.argmax(aum))
        o = np.ones(P["R"]); o[r] = 3.0
        v = verdade_odds(o)
        out["adversarial_regiao"], out["adversarial_aumento"] = r, aum[r]
        for m in "DC":
            out[f"adversarial|por_base|{m}"] = resumo(pls[m], sim(v, pls[m]))
        salvar("cenarios", out)

    print(f"tempo total {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["disp", "suav", "viagem", "delta_fino", "turnos30", "prioridade_agrupada", "principal", "sens", "delta", "fronteira", "pares", "apertado", "cenarios", "r9", "r9b", "r10", "r11", "mascara2", "r12", "r13"])
