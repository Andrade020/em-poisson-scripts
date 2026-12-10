"""Dimensionamento e simulacao para o experimento operacional v2 (revisto na rodada 2).

Dimensionamento:
- por base (conservador): carga oferecida modificada (MOL), m_r(s) = int lambda_r(s-x) P(B>x) dx;
  em cada meia hora, c = menor inteiro com ErlangB(c, m) <= beta no pior instante (subgrade de
  5 min); c = 0 com carga zero.
- conjunto (cidade): frota total por meia hora = menor c com ErlangC(c, m_cidade) <= alpha
  (probabilidade de espera), no pior instante; repartida entre as bases pela carga MOL de cada
  regiao (maiores restos). Mesma regra para qualquer estimativa de demanda.
- PSA (sensibilidade): a = lambda * tau.

Simulacao (semana periodica, eventos discretos):
- chamadas Poisson nao homogeneas por regiao e meia hora; cada chamada recebe uma posicao
  sorteada entre as chamadas localizadas daquela regiao (amostra fornecida pela Rede);
- despacho da ambulancia livre mais proxima da chamada (qualquer base); se nenhuma estiver
  livre, fila unica FIFO;
- tempo ocupado = deslocamento ate a chamada + residual com media tau_res (atendimento,
  transporte, liberacao); assim a ambulancia nunca e liberada antes de chegar;
- se a escala de uma base cai, ambulancias ocupadas saem ao terminar;
- ao fim das semanas medidas, as chegadas param e a escala continua ate a fila esvaziar: toda
  chamada medida e despachada e entra no denominador (atendimentos em curso podem nao terminar).
- 'utilizacao' = horas ocupadas das chamadas medidas / horas escaladas no periodo medido
  (razao carga/escala, nao a ocupacao instantanea).
"""
import heapq
import numpy as np

SUB = 6          # subpassos de 5 min por meia hora


def erlang_b(c, a):
    c = np.asarray(c, int)
    a = np.asarray(a, float)
    cm = int(c.max()) if c.size else 0
    B = np.ones(np.broadcast(c, a).shape)
    out = np.where(c == 0, 1.0, 0.0) * np.ones_like(B)
    for k in range(1, cm + 1):
        B = a * B / (k + a * B)
        out = np.where(c == k, B, out)
    return out


def servidores(a, beta, cmax=400):
    """Menor c >= 0 com B(c, a) <= beta; c = 0 quando a = 0."""
    a = np.asarray(a, float)
    c = np.zeros(a.shape, int)
    B = np.ones(a.shape)
    pend = a > 0
    k = 0
    while pend.any():
        k += 1
        if k > cmax:
            raise ValueError("cmax insuficiente")
        B = np.where(pend, a * B / (k + a * B), B)
        ok = pend & (B <= beta)
        c[ok] = k
        pend &= ~ok
    return c


def servidores_espera(a, alpha, cmax=2000):
    """Menor c > a com ErlangC(c, a) <= alpha; c = 0 quando a = 0."""
    a = np.asarray(a, float)
    c = np.zeros(a.shape, int)
    B = np.ones(a.shape)
    pend = a > 0
    k = 0
    while pend.any():
        k += 1
        if k > cmax:
            raise ValueError("cmax insuficiente")
        B = np.where(pend, a * B / (k + a * B), B)
        with np.errstate(divide="ignore", invalid="ignore"):
            Cw = np.where(k > a, k * B / (k - a * (1 - B)), 1.0)
        ok = pend & (Cw <= alpha)
        c[ok] = k
        pend &= ~ok
    return c


def sobrevivencia(x, tau, dist):
    if dist == "exp":
        return np.exp(-x / tau)
    if dist == "det":
        return (x < tau).astype(float)
    if dist == "lognorm":           # CV = 0,5
        from scipy.stats import lognorm
        s = np.sqrt(np.log(1.25))
        return lognorm.sf(x, s, scale=tau / np.sqrt(1.25))
    raise ValueError(dist)


def carga_mol(lam, tau, dist="exp", fino=60):
    """lam[r, w] (por hora) -> m[r, w*SUB] na subgrade de 5 min, semana periodica.
    Integra o nucleo P(B > x) por ponto medio em `fino` subintervalos de cada passo de 5 min."""
    R, W = lam.shape
    h = 0.5 / SUB
    l_sub = np.repeat(lam, SUB, axis=1)
    xmax = min(12 * tau, 24 * 7)
    K = int(np.ceil(xmax / h))
    u = (np.arange(fino) + 0.5) / fino
    ker = np.array([sobrevivencia((k + u) * h, tau, dist).mean() * h for k in range(K)])
    m = np.zeros((R, W * SUB))
    for k in range(K):
        m += ker[k] * np.roll(l_sub, k + 1, axis=1)
    return m


def plano(lam, tau, beta, regra="mol", dist="exp"):
    """Escala por base c[r, w]."""
    if regra == "psa":
        return servidores(lam * tau, beta)
    m = carga_mol(lam, tau, dist)
    R, W = lam.shape
    return servidores(m, beta).reshape(R, W, SUB).max(axis=2)


def frota_conjunta(lam_total, tau, alpha, dist="exp"):
    """Frota da cidade por meia hora (vetor W) pela meta de espera de Erlang C sobre a MOL."""
    m = carga_mol(lam_total[None, :], tau, dist)[0]
    W = lam_total.size
    return servidores_espera(m, alpha).reshape(W, SUB).max(axis=1)


def repartir(frota, lam, tau, dist="exp", piso=0):
    """Reparte a frota de cada meia hora entre as bases pela carga MOL de cada regiao
    (maiores restos). Mesma regra para qualquer estimativa. Com piso=1, cada regiao com
    carga positiva recebe antes uma ambulancia (se a frota der; senao, as de maior carga)."""
    m = carga_mol(lam, tau, dist).reshape(lam.shape[0], lam.shape[1], SUB).mean(axis=2)
    R, W = lam.shape
    out = np.zeros((R, W), int)
    for w in range(W):
        K = int(frota[w])
        tot = m[:, w].sum()
        if K == 0 or tot <= 0:
            continue
        if piso:
            pos = np.flatnonzero(m[:, w] > 0)
            if K <= pos.size:
                out[pos[np.argsort(-m[pos, w])[:K]], w] = 1
                continue
            out[pos, w] = 1
            K -= pos.size
        q = K * m[:, w] / tot
        base = np.floor(q).astype(int)
        resto = K - base.sum()
        ordem = np.argsort(-(q - base))
        base[ordem[:resto]] += 1
        out[:, w] += base
    return out


def plano_turnos(c, inicio_dia=14, horas=12):
    """Escala constante em turnos de `horas` (07-19 e 19-07): maximo no turno."""
    R, W = c.shape
    T, L = 48, horas * 2
    out = c.copy()
    for g in range(W // T):
        for s0 in range(inicio_dia, inicio_dia + T, L):
            idx = [(g * T + s) % W for s in range(s0, s0 + L)]
            out[:, idx] = c[:, idx].max(axis=1, keepdims=True)
    return out


class Rede:
    """Geometria por ponto: para cada regiao r, uma amostra de posicoes de chamadas e os
    tempos de deslocamento (min) de cada base ate cada posicao."""

    def __init__(self, pontos_lat, pontos_lon, regiao, blat, blon, dist_km_fn,
                 fator_rota=1.3, vel_kmh=30.0, saida_min=2.0, max_pontos=1500, seed=0):
        rng = np.random.default_rng(seed)
        R = len(blat)
        self.tt, self.ordem = [], []
        own = []
        for r in range(R):
            idx = np.flatnonzero(regiao == r)
            if idx.size > max_pontos:
                idx = rng.choice(idx, max_pontos, replace=False)
            if idx.size == 0:
                self.tt.append(None); self.ordem.append(None); continue
            d = dist_km_fn(pontos_lat[idx, None], pontos_lon[idx, None], blat[None], blon[None])
            tt = saida_min + 60.0 * fator_rota * d / vel_kmh               # (P, B) minutos
            self.tt.append(tt)
            self.ordem.append(np.argsort(tt, axis=1))
            own.append(tt[:, r].mean())
        self.viagem_propria_media_h = float(np.mean(own)) / 60.0


def simular(lam, c, rede, tau, dist="exp", semanas=30, aquec=2, seed=0, k_gama=None,
            limiar=15.0, fator_vel=1.0, fator_noite=1.0, retorno=False, fator_base=None):
    """Simula a escala c sob a demanda lam (por hora); tau = tempo ocupado medio total para
    despacho pela propria base (o residual tem media tau - viagem propria media)."""
    rng = np.random.default_rng(seed)
    R, W = lam.shape
    if c.sum() == 0 and lam.sum() > 0:
        raise ValueError("escala sem nenhuma ambulancia e demanda positiva")
    H = W * 0.5
    tau_res = max(tau - rede.viagem_propria_media_h, 0.05)
    # viagem propria media por regiao (min), para o retorno extra dos despachos entre bases
    propria_r = np.array([rede.tt[r][:, r].mean() if rede.tt[r] is not None else 0.0
                          for r in range(len(rede.tt))])
    if dist == "exp":
        amostra_s = lambda n: rng.exponential(tau_res, n)
    elif dist == "det":
        amostra_s = lambda n: np.full(n, tau_res)
    else:
        s = np.sqrt(np.log(1.25))
        amostra_s = lambda n: rng.lognormal(np.log(tau_res / np.sqrt(1.25)), s, n)

    tempos, regs = [], []
    for k in range(semanas + aquec):
        lk = lam
        if k_gama is not None:
            f = rng.gamma(k_gama, 1 / k_gama, size=(R, 7))
            lk = lam * np.repeat(f, 48, axis=1)
        n = rng.poisson(lk * 0.5)
        rr, ww = np.nonzero(n)
        cnt = n[rr, ww]
        rr = np.repeat(rr, cnt); ww = np.repeat(ww, cnt)
        tempos.append(k * H + (ww + rng.random(ww.size)) * 0.5)
        regs.append(rr)
    tempos = np.concatenate(tempos); regs = np.concatenate(regs)
    o = np.argsort(tempos, kind="stable")
    tempos, regs = tempos[o], regs[o]
    pts = np.array([rng.integers(rede.tt[r].shape[0]) for r in regs]) if regs.size else np.array([], int)
    resid = amostra_s(tempos.size)

    livre = np.zeros(R, int); sair = np.zeros(R, int); alvo = np.zeros(R, int)
    ev, fila = [], []
    t0_med, t_fim_ch = aquec * H, (semanas + aquec) * H
    resp = np.full(tempos.size, np.nan)
    propria = np.zeros(tempos.size, bool)
    esperou = np.zeros(tempos.size, bool)
    espera = np.zeros(tempos.size)
    horas_servico = 0.0
    horas_ocupadas = 0.0
    horas_extra = 0.0
    sair_t = [[] for _ in range(R)]          # instantes em que cada saida da escala foi marcada
    viagem_min = np.full(tempos.size, np.nan)

    def despacha(i, agora, esperando=False):
        nonlocal horas_ocupadas
        r, p = regs[i], pts[i]
        hora = (agora % 24.0)
        fv = fator_vel * (fator_noite if hora < 6.0 else 1.0)
        if fator_base is None:
            ordem_b = rede.ordem[r][p]
        else:
            livres = np.flatnonzero(livre > 0)
            if livres.size == 0:
                return False
            ef = 2.0 + (rede.tt[r][p, livres] - 2.0) / (fv * fator_base[livres])
            ordem_b = [int(livres[np.argmin(ef)])]
        for b in ordem_b:
            if livre[b] > 0:
                livre[b] -= 1
                fb = 1.0 if fator_base is None else fator_base[b]
                tt_min = 2.0 + (rede.tt[r][p, b] - 2.0) / (fv * fb)   # 2 min de saida + direcao
                viagem_h = tt_min / 60.0
                ocup = viagem_h + resid[i]
                if retorno and b != r:
                    # a volta para a base b e mais longa que a volta media para a propria base
                    ocup += max(tt_min - propria_r[r], 0.0) / 60.0
                heapq.heappush(ev, (agora + ocup, int(b)))
                if tempos[i] >= t0_med and tempos[i] < t_fim_ch:
                    resp[i] = (agora - tempos[i]) * 60.0 + tt_min
                    propria[i] = (b == r)
                    esperou[i] = esperando
                    espera[i] = (agora - tempos[i]) * 60.0
                    viagem_min[i] = tt_min
                    horas_ocupadas += ocup
                return True
        return False

    def contar_extra(agora, t_marca):
        nonlocal horas_extra
        if t0_med <= t_marca < t_fim_ch:
            horas_extra += agora - t_marca

    def ajusta(novo, agora):
        for b in range(R):
            d = novo[b] - alvo[b]
            if d > 0:
                volta = min(d, sair[b]); sair[b] -= volta; livre[b] += d - volta
                for _ in range(volta):
                    contar_extra(agora, sair_t[b].pop(0))
            elif d < 0:
                tira = min(-d, livre[b]); livre[b] -= tira; sair[b] += -d - tira
                sair_t[b].extend([agora] * (-d - tira))
            alvo[b] = novo[b]
        while fila and livre.sum() > 0:
            despacha(fila.pop(0), agora, esperando=True)

    janela, prox_janela, i = 0, 0.0, 0
    nch = tempos.size
    while True:
        prox_ev = ev[0][0] if ev else np.inf
        prox_ch = tempos[i] if i < nch else np.inf
        agora = min(prox_janela, prox_ev, prox_ch)
        if agora == np.inf or (i >= nch and not fila and agora == prox_janela and agora >= t_fim_ch):
            break
        if agora == prox_janela:
            ajusta(c[:, janela % W], agora)
            if t0_med <= agora < t_fim_ch:
                horas_servico += c[:, janela % W].sum() * 0.5
            janela += 1
            prox_janela = janela * 0.5
        elif agora == prox_ev:
            _, b = heapq.heappop(ev)
            if sair[b] > 0:
                sair[b] -= 1
                contar_extra(agora, sair_t[b].pop(0))
            elif fila:
                livre[b] += 1
                despacha(fila.pop(0), agora, esperando=True)
            else:
                livre[b] += 1
        else:
            if not despacha(i, agora):
                fila.append(i)
            i += 1
    m = (tempos >= t0_med) & (tempos < t_fim_ch)
    rt = resp[m]
    assert not np.isnan(rt).any(), "chamada medida nao atendida"
    rm = regs[m]
    cnt = np.bincount(rm, minlength=R)
    bom = np.bincount(rm, weights=(rt <= limiar), minlength=R)
    elegivel = cnt >= 7 * semanas
    frac_r = np.where(elegivel, bom / np.maximum(cnt, 1), np.inf)
    return dict(
        chamadas_semana=float(m.sum() / semanas),
        horas_amb_semana=float(horas_servico / semanas),
        utilizacao=float(horas_ocupadas / max(horas_servico, 1e-9)),
        resp_media_min=float(rt.mean()),
        resp_p90_min=float(np.quantile(rt, 0.9)),
        frac_ate_10min=float((rt <= 10).mean()),
        frac_ate_20min=float((rt <= 20).mean()),
        viagem_media_min=float(np.nanmean(viagem_min[m])),
        horas_extra_semana=float(horas_extra / semanas),
        frac_ate_15min_madrugada=float((rt[(tempos[m] % 24.0) < 6.0] <= limiar).mean()),
        frac_ate_15min_dia=float((rt[((tempos[m] % 24.0) >= 8.0) & ((tempos[m] % 24.0) < 20.0)] <= limiar).mean()),
        frac_ate_15min=float((rt <= limiar).mean()),
        frac_fila=float(esperou[m].mean()),
        espera_media_min=float(espera[m].mean()),
        espera_p99_min=float(np.quantile(espera[m], 0.99)),
        frac_propria_base=float(propria[m].mean()),
        pior_regiao_frac_ate_15min=float(frac_r.min()),
        pior_regiao=int(np.argmin(frac_r)),
        frac_regiao=np.where(cnt > 0, bom / np.maximum(cnt, 1), np.nan).tolist(),
    )
