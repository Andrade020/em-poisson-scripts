"""Dados do experimento operacional v2 (SAMU-Rio, 2016-2017).

Diferencas em relacao a rio_operacional.py (v1), por causa dos pareceres da rodada 1:
- cada chamada LOCALIZADA vai para a base mais proxima pelas suas proprias coordenadas
  (Voronoi por ponto, 34 bases), em vez do centroide da zona 10x10;
- as chamadas localizadas tem data, o que permite separar 2016 (treino) e 2017 (teste);
- as chamadas SEM local so existem como totais por (prioridade, dia-tipo, meia hora)
  (arquivo Rect10x10/missing_calls.dat; o indice n do arquivo e um posto, nao a semana).

Convencoes: c = prioridade 0..2; w = g*48 + t, g = dia-tipo (g=0 sexta, pois a serie
comeca em 01/01/2016, uma sexta), t = meia hora 0..47. Taxas em chamadas por hora.
"""
import numpy as np
import pandas as pd

import os
RAIZ = os.environ.get("LASPATED", "LASPATED_Replication")
EVENTOS = f"{RAIZ}/Data/sorted_events.csv"
BASES = f"{RAIZ}/Data/bases.csv"
RECT = f"{RAIZ}/Missing_Data/Rect10x10"
C, G, T = 3, 7, 48
W = G * T
DT = 0.5
INICIO = pd.Timestamp("2016-01-01")
KX = np.cos(np.deg2rad(-22.9))          # escala da longitude
KM_GRAU = 111.32


def bases():
    b = pd.read_csv(BASES)
    return b.lat.to_numpy(), b.lon.to_numpy()


def dist_km(lat1, lon1, lat2, lon2):
    dy = (np.asarray(lat1) - np.asarray(lat2)) * KM_GRAU
    dx = (np.asarray(lon1) - np.asarray(lon2)) * KM_GRAU * KX
    return np.hypot(dx, dy)


def eventos():
    d = pd.read_csv(EVENTOS)
    ts = pd.to_datetime(d.data_hora, format="%m/%d/%y %H:%M:%S")
    dia = (ts.dt.normalize() - INICIO).dt.days.to_numpy()
    t = (ts.dt.hour * 2 + ts.dt.minute // 30).to_numpy()
    g = dia % 7
    blat, blon = bases()
    # base mais proxima de cada chamada (em blocos, para pouca RAM)
    reg = np.empty(len(d), int)
    dmin = np.empty(len(d))
    lat, lon = d.lat.to_numpy(), d.long.to_numpy()
    for s in range(0, len(d), 20000):
        D = dist_km(lat[s:s + 20000, None], lon[s:s + 20000, None], blat[None], blon[None])
        reg[s:s + 20000] = D.argmin(1)
        dmin[s:s + 20000] = D.min(1)
    return pd.DataFrame(dict(c=d.prioridade.to_numpy(), dia=dia, w=g * T + t, r=reg,
                             dist=dmin, lat=lat, lon=lon))


def exposicao(dias):
    """Numero de dias de cada dia-tipo no conjunto de dias dado -> N por janela w."""
    dias = np.asarray(sorted(set(dias)))
    Ng = np.bincount(dias % 7, minlength=G).astype(float)
    return np.repeat(Ng, T)


def info_N():
    linhas = open(f"{RECT}/info.dat").read().split("\n")
    Ng = np.array([int(x) for x in linhas[1].split()], float)
    return np.repeat(Ng, T)


def sem_local():
    """M0[c, w]: totais de chamadas sem local (somados sobre o indice-posto n)."""
    M0 = np.zeros((C, W))
    for linha in open(f"{RECT}/missing_calls.dat"):
        tk = linha.split()
        if len(tk) < 6:
            continue
        t, g, p, k = int(tk[0]), int(float(tk[1])), int(tk[3]), int(tk[5])
        M0[p, g * T + t] += k
    return M0


def localizados_rect():
    """Totais M1[c, w] do arquivo Rect10x10 (para conferir o mapeamento)."""
    M1 = np.zeros((C, W))
    for linha in open(f"{RECT}/arrivals.dat"):
        tk = linha.split()
        if len(tk) < 6:
            continue
        t, g, p, k = int(tk[0]), int(float(tk[1])), int(tk[3]), int(tk[5])
        M1[p, g * T + t] += k
    return M1


def contagens(ev, R, mascara=None):
    """M1[c, r, w] das chamadas localizadas (opcionalmente so as de `mascara`)."""
    e = ev if mascara is None else ev[mascara]
    M1 = np.zeros((C, R, W))
    np.add.at(M1, (e.c.to_numpy(), e.r.to_numpy(), e.w.to_numpy()), 1)
    return M1


def populacao_por_regiao(R):
    """Populacao residencial (pop.dat, coluna 4) das zonas 10x10, atribuida a base mais proxima."""
    blat, blon = bases()
    pop = np.zeros(R)
    for linha in open(f"{RECT}/pop.dat"):
        tk = linha.split()
        if len(tk) < 5:
            continue
        la, lo, pp = float(tk[1]), float(tk[2]), float(tk[4])
        pop[dist_km(la, lo, blat, blon).argmin()] += pp
    return pop


def vizinhos(R):
    """Adjacencia Voronoi das bases (triangulacao de Delaunay em coordenadas planas)."""
    from scipy.spatial import Delaunay
    blat, blon = bases()
    xy = np.c_[blon * KM_GRAU * KX, blat * KM_GRAU]
    tri = Delaunay(xy)
    A = np.zeros((R, R), bool)
    for s in tri.simplices:
        for a in s:
            for b in s:
                if a != b:
                    A[a, b] = True
    return A
