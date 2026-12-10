# -*- coding: utf-8 -*-
"""
Impacto operacional da correcao de chamadas sem local: dimensionamento de
ambulancias no SAMU-Rio (dados do repositorio LASPATED_Replication).

Dados (Missing_Data/Rect10x10):
  arrivals.dat       t g i p n count  -- localizados; ATENCAO: n NAO e a semana,
                     e o posto entre as semanas com contagem > 0 da celula
                     (formato esparso compactado; ver notas/resultados.md).
                     So as somas em n sao usadas aqui.
  missing_calls.dat  t g -1 p n count flag  -- sem local, idem.
  info.dat           linha 2: N_g = numero de dias do tipo g (g=0 e sexta-feira).
  pop.dat            zona, lat, lon, ?, populacao (coluna 4), ...
  ../../Data/bases.csv  34 bases de ambulancia (lat, lon).

Desenho:
  - zonas -> regiao da base mais proxima (Voronoi pelos centroides);
  - demanda por regiao r e janela de 30 min w (336 por semana), somando as
    3 prioridades (todas geram despacho);
  - tres estimativas de intensidade (chamadas/hora):
      D: descartando chamadas sem local          lam = M1 / (N D)
      C: correcao MAR (MLE fechado do modelo)    lam_i = S M1_i / M1.
      P: alocacao por populacao (plug-in)        lam_i = (M1_i + pi_i M0)/(N D)
  - numero de ambulancias c(r,w) = menor c com ErlangB(c, lam*tau) <= beta
    (sistema de perda M/G/c/c; insensivel a distribuicao do servico; aproximacao
    estacionaria ponto a ponto por janela);
  - bloqueio realizado de uma frota dimensionada com D (ou P) quando a demanda
    e C: ErlangB(c_D, a_C);
  - incerteza: bootstrap parametrico (somas Poisson) com B replicas;
  - sensibilidade MNAR: alocacao dos sem-local proporcional a M1_i * g_i,
    log g_i ~ N(0, sigma^2) por zona (sigma calibrado em Chicago, ver JSON).

Uso: python rio_operacional.py  -> resultados_rio_operacional.json
"""
import json
import numpy as np

BASE = "LASPATED_Replication/Missing_Data/Rect10x10"
BASES = "LASPATED_Replication/Data/bases.csv"
T48, G7, P3 = 48, 7, 3
W = T48 * G7
DT = 0.5                         # horas por janela
TAUS = [0.75, 1.0, 1.5]          # duracao media do servico (h)
BETA = 0.05                      # meta de bloqueio
B_BOOT = 200
SIGMAS = [0.29, 0.5, 0.75]       # 0.29 = DP do log-odds por area em Chicago
                                 # (logs/sigma_mnar_chicago_2026-12-09.log)
N_MNAR = 200
SEED = 20261209


def load():
    info = open(f"{BASE}/info.dat").read().split("\n")
    I = int(info[0].split()[2])
    Ng = np.array([int(x) for x in info[1].split()], float)       # (7,)
    M1 = np.zeros((P3, I, W))
    M0 = np.zeros((P3, W))
    for line in open(f"{BASE}/arrivals.dat"):
        tk = line.split()
        if len(tk) < 6:
            continue
        t, g, i, p, c = int(tk[0]), int(float(tk[1])), int(tk[2]), int(tk[3]), int(tk[5])
        M1[p, i, g * T48 + t] += c
    for line in open(f"{BASE}/missing_calls.dat"):
        tk = line.split()
        if len(tk) < 6:
            continue
        t, g, p, c = int(tk[0]), int(float(tk[1])), int(tk[3]), int(tk[5])
        M0[p, g * T48 + t] += c
    pop = np.zeros(I)
    lat = np.zeros(I)
    lon = np.zeros(I)
    for line in open(f"{BASE}/pop.dat"):
        tk = line.split()
        if len(tk) < 5:
            continue
        z = int(tk[0])
        lat[z], lon[z], pop[z] = float(tk[1]), float(tk[2]), float(tk[4])
    Nw = np.repeat(Ng, T48)                                          # (W,)
    return M1, M0, Nw, pop, lat, lon


def regions(lat, lon):
    b = np.loadtxt(BASES, delimiter=",", skiprows=1)
    kx = np.cos(np.deg2rad(-22.9))
    d2 = ((lat[:, None] - b[None, :, 0]) ** 2
          + (kx * (lon[:, None] - b[None, :, 1])) ** 2)
    return d2.argmin(1), b.shape[0]


def estimates(M1, M0, Nw, pi):
    den = Nw * DT                                                    # (W,)
    lamD = M1 / den
    m1dot = M1.sum(1)                                                # (P,W)
    S = (m1dot + M0) / den
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(m1dot[:, None, :] > 0, M1 / m1dot[:, None, :], 0.0)
    lamC = S[:, None, :] * share
    # celulas sem nenhum localizado: MLE coloca a massa nas zonas com M1>0;
    # se m1dot=0, o total S nao e alocado (registrado no JSON)
    lamP = (M1 + pi[None, :, None] * M0[:, None, :]) / den
    return lamD, lamC, lamP


def to_regions(lam, reg, R):
    tot = lam.sum(0)                                                 # (I,W)
    out = np.zeros((R, tot.shape[1]))
    np.add.at(out, reg, tot)
    return out


def erlang_b(c, a):
    """B(c,a) vetorizado; c inteiro >= 0 (array), a >= 0 (array)."""
    c = np.asarray(c, int)
    a = np.asarray(a, float)
    B = np.ones_like(a)
    cmax = int(c.max()) if c.size else 0
    out = np.where(c == 0, 1.0, 0.0)
    for k in range(1, cmax + 1):
        B = a * B / (k + a * B)
        out = np.where(c == k, B, out)
    return out


def servers(a, beta=BETA, cmax=200):
    a = np.asarray(a, float)
    c = np.zeros(a.shape, int)
    B = np.ones_like(a)
    done = B <= beta
    for k in range(1, cmax + 1):
        B = a * B / (k + a * B)
        newly = (~done) & (B <= beta)
        c[newly] = k
        done |= newly
        if done.all():
            break
    return c


def metricas(lamR_plan, lamR_true, tau):
    a_true = lamR_true * tau
    c_plan = servers(lamR_plan * tau)
    c_true = servers(a_true)
    Bp = erlang_b(c_plan, a_true)
    peso = lamR_true / lamR_true.sum()
    return dict(
        amb_horas_semana_plano=float(c_plan.sum() * DT),
        amb_horas_semana_necessarias=float(c_true.sum() * DT),
        deficit_amb_horas_pct=float(100 * (1 - c_plan.sum() / c_true.sum())),
        frota_pico_plano=int(c_plan.sum(0).max()),
        frota_pico_necessaria=int(c_true.sum(0).max()),
        bloqueio_realizado_medio=float((peso * Bp).sum()),
        bloqueio_alvo_atingido_medio=float((peso * erlang_b(c_true, a_true)).sum()),
        frac_janelas_regiao_bloqueio_acima_2beta=float(
            (Bp[a_true > 0] > 2 * BETA).mean()),
        chamadas_perdidas_semana=float((lamR_true * DT * Bp).sum()),
        chamadas_perdidas_semana_plano_correto=float(
            (lamR_true * DT * erlang_b(c_true, a_true)).sum()),
        janelas_regiao_subdimensionadas=int((c_plan < c_true).sum()),
        amb_horas_realocadas=float(np.abs(c_plan - c_true).sum() * DT / 2),
    )


def perfil_horario(lamR_plan, lamR_true, tau):
    """Deficit de ambulancias por hora do dia (media sobre dias), para figura."""
    cp = servers(lamR_plan * tau).sum(0).reshape(G7, T48)
    ct = servers(lamR_true * tau).sum(0).reshape(G7, T48)
    return dict(c_plano=cp.mean(0).round(3).tolist(),
                c_necessario=ct.mean(0).round(3).tolist())


def main():
    rng = np.random.default_rng(SEED)
    M1, M0, Nw, pop, lat, lon = load()
    I = M1.shape[1]
    reg, R = regions(lat, lon)
    pi = pop / pop.sum()
    lamD, lamC, lamP = estimates(M1, M0, Nw, pi)
    LD, LC, LP = (to_regions(x, reg, R) for x in (lamD, lamC, lamP))

    p_hat = M0.sum() / (M0.sum() + M1.sum())
    sem_loc_nao_alocavel = float(M0[M1.sum(1) == 0].sum())
    out = dict(
        dados=dict(zonas=I, zonas_com_chamadas=int((M1.sum((0, 2)) > 0).sum()),
                   regioes_bases=R, regioes_com_zona=int(len(np.unique(reg))),
                   N_por_tipo_de_dia=Nw[::T48].astype(int).tolist(),
                   localizados=int(M1.sum()), sem_local=int(M0.sum()),
                   p_global=round(float(p_hat), 4),
                   sem_local_em_celulas_sem_localizados=sem_loc_nao_alocavel,
                   chamadas_por_hora_media_C=round(float(LC.sum(0).mean()), 3),
                   chamadas_por_hora_media_D=round(float(LD.sum(0).mean()), 3)),
        parametros=dict(taus_h=TAUS, beta=BETA, B_boot=B_BOOT, seed=SEED,
                        sigmas_mnar=SIGMAS, n_mnar=N_MNAR),
        resultados={})

    for tau in TAUS:
        res = dict(
            D_vs_C=metricas(LD, LC, tau),
            P_vs_C=metricas(LP, LC, tau),
            perfil_D_vs_C=perfil_horario(LD, LC, tau))
        # bootstrap parametrico do deficit D vs C
        boot = []
        for _ in range(B_BOOT):
            m1b = rng.poisson(M1)
            m0b = rng.poisson(M0)
            d, c, _p = estimates(m1b, m0b, Nw, pi)
            mb = metricas(to_regions(d, reg, R), to_regions(c, reg, R), tau)
            boot.append([mb["deficit_amb_horas_pct"], mb["bloqueio_realizado_medio"],
                         mb["frota_pico_necessaria"] - mb["frota_pico_plano"]])
        boot = np.array(boot)
        # o dimensionamento inteiro e nao linear: a distribuicao bootstrap e
        # deslocada; reporta-se o erro-padrao e o intervalo bootstrap basico
        # (2*est - quantis), alem dos percentis brutos.
        est = np.array([res["D_vs_C"]["deficit_amb_horas_pct"],
                        res["D_vs_C"]["bloqueio_realizado_medio"],
                        res["D_vs_C"]["frota_pico_necessaria"]
                        - res["D_vs_C"]["frota_pico_plano"]])
        q = np.percentile(boot, [2.5, 97.5], axis=0)
        res["bootstrap_D_vs_C"] = dict(
            nomes=["deficit_amb_horas_pct", "bloqueio_realizado_medio",
                   "diferenca_frota_pico"],
            estimativa=est.round(4).tolist(),
            media_bootstrap=boot.mean(0).round(4).tolist(),
            se_bootstrap=boot.std(0, ddof=1).round(4).tolist(),
            ic95_basico=[(2 * est - q[1]).round(4).tolist(),
                         (2 * est - q[0]).round(4).tolist()],
            percentis_2_5_97_5=q.round(4).tolist())
        # sensibilidade MNAR: verdade alternativa compativel com os dados
        sens = {}
        for sig in SIGMAS:
            bl, rel = [], []
            for _ in range(N_MNAR):
                g = np.exp(sig * rng.standard_normal(I))
                w = M1 * g[None, :, None]
                ws = w.sum(1, keepdims=True)
                alloc = np.where(ws > 0, w / np.where(ws > 0, ws, 1), 0.0)
                lamT = (M1 + alloc * M0[:, None, :]) / (Nw * DT)
                mt = metricas(LC, to_regions(lamT, reg, R), tau)
                bl.append(mt["bloqueio_realizado_medio"])
                rel.append(mt["amb_horas_realocadas"])
            sens[f"sigma={sig}"] = dict(
                bloqueio_realizado_medio=round(float(np.mean(bl)), 4),
                bloqueio_p95=round(float(np.percentile(bl, 95)), 4),
                amb_horas_realocadas_media=round(float(np.mean(rel)), 1))
        res["MNAR_C_planejado_vs_verdade_alternativa"] = sens
        out["resultados"][f"tau={tau}"] = res
        print(f"tau={tau}h", json.dumps({k: v for k, v in res.items()
                                          if not k.startswith("perfil")},
                                         ensure_ascii=False), flush=True)
    print(json.dumps(out["dados"], ensure_ascii=False))
    json.dump(out, open("resultados_rio_operacional.json", "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
