# -*- coding: utf-8 -*-
"""
Verificacoes independentes de rio_operacional.py.

1. Erlang-B contra a formula direta B(c,a) = (a^c/c!) / sum_k a^k/k!.
2. servers() contra busca exaustiva.
3. Teste nulo: sem chamadas sem local (M0 = 0), D == C e deficit = 0.
4. Sensibilidade ao agrupamento: (a) regioes = 34 bases (Voronoi, principal);
   (b) regioes = zonas da grade (sem agregacao); (c) um unico pool na cidade.
5. Perfil do deficit por hora do dia (dia x noite).

Uso: python verifica_operacional.py  -> resultados_verifica_operacional.json
"""
import json
import math
import numpy as np
import rio_operacional as ro


def erlang_direto(c, a):
    num = a ** c / math.factorial(c)
    return num / sum(a ** k / math.factorial(k) for k in range(c + 1))


def main():
    out = {}
    # 1
    grid = [(c, a) for c in range(0, 15) for a in (0.05, 0.3, 1.0, 2.5, 6.0)]
    err = max(abs(float(ro.erlang_b(np.array([c]), np.array([a]))[0])
                  - erlang_direto(c, a)) for c, a in grid)
    out["erlang_b_erro_max_vs_formula_direta"] = err
    # 2
    a = np.array([0.01, 0.2, 0.9, 1.7, 3.3, 7.5])
    c_vec = ro.servers(a)
    c_bf = [next(c for c in range(200) if erlang_direto(c, x) <= ro.BETA) for x in a]
    out["servers_igual_forca_bruta"] = bool(np.array_equal(c_vec, c_bf))
    # dados
    M1, M0, Nw, pop, lat, lon = ro.load()
    reg, R = ro.regions(lat, lon)
    pi = pop / pop.sum()
    # 3
    lD, lC, _ = ro.estimates(M1, np.zeros_like(M0), Nw, pi)
    m = ro.metricas(ro.to_regions(lD, reg, R), ro.to_regions(lC, reg, R), 1.0)
    out["teste_nulo_M0_zero"] = dict(
        max_dif_lambda=float(np.abs(lD - lC).max()),
        deficit_pct=m["deficit_amb_horas_pct"])
    # 4
    lamD, lamC, _ = ro.estimates(M1, M0, Nw, pi)
    I = M1.shape[1]
    agrup = {"bases_voronoi": (reg, R),
             "zonas_da_grade": (np.arange(I), I),
             "pool_unico": (np.zeros(I, int), 1)}
    sens = {}
    for nome, (rg, RR) in agrup.items():
        for tau in ro.TAUS:
            mm = ro.metricas(ro.to_regions(lamD, rg, RR), ro.to_regions(lamC, rg, RR), tau)
            sens[f"{nome}|tau={tau}"] = dict(
                deficit_pct=round(mm["deficit_amb_horas_pct"], 2),
                pico_plano=mm["frota_pico_plano"],
                pico_necessario=mm["frota_pico_necessaria"],
                bloqueio_D=round(mm["bloqueio_realizado_medio"], 4),
                bloqueio_C=round(mm["bloqueio_alvo_atingido_medio"], 4))
    out["sensibilidade_agrupamento"] = sens
    # 5 perfil dia x noite (tau = 1 h, bases)
    LD, LC = ro.to_regions(lamD, reg, R), ro.to_regions(lamC, reg, R)
    cp = ro.servers(LD * 1.0).sum(0).reshape(ro.G7, ro.T48)
    ct = ro.servers(LC * 1.0).sum(0).reshape(ro.G7, ro.T48)
    hora = np.arange(ro.T48) // 2
    noite = (hora < 6)
    dia = (hora >= 8) & (hora < 20)
    p_t = M0.sum(0) / (M0.sum(0) + M1.sum((0, 1)))
    p_t = p_t.reshape(ro.G7, ro.T48)
    out["perfil_tau1"] = dict(
        deficit_pct_noite_0a6h=round(float(100 * (1 - cp[:, noite].sum() / ct[:, noite].sum())), 2),
        deficit_pct_dia_8a20h=round(float(100 * (1 - cp[:, dia].sum() / ct[:, dia].sum())), 2),
        p_medio_noite=round(float(p_t[:, noite].mean()), 3),
        p_medio_dia=round(float(p_t[:, dia].mean()), 3))
    print(json.dumps(out, indent=1, ensure_ascii=False))
    json.dump(out, open("resultados_verifica_operacional.json", "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
