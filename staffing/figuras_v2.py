"""Figuras do manuscrito v2 (PDF estatico).
Fig. 1: (a) proporcao sem local por hora do dia; (b) ambulancias de servico por hora, planos D e C.
Fig. 2: mapa das 34 regioes de base, cor = deficit relativo de ambulancias-hora de D frente a C.
Paleta: referencia da skill dataviz (azul #257de0, laranja #f47230; sequencial azul).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import os
import rio_v2_dados as rd
OUT = os.environ.get("SAIDA", "../paper/v2")
os.makedirs(OUT, exist_ok=True)

AZUL, LARANJA, TXT, TXT2 = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})

pl = np.load("rio_v2_planos.npz")
M0 = rd.sem_local().sum(0)                       # (W,)
M1 = rd.localizados_rect().sum(0)
p_w = (M0 / (M0 + M1)).reshape(7, 48)
horas = np.arange(48) / 2

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
ax[0].plot(horas, p_w.mean(0), color=AZUL, lw=2)
ax[0].set_xlabel("hour of day"); ax[0].set_ylabel("share of calls without location")
ax[0].set_xticks(range(0, 25, 6)); ax[0].set_ylim(0, None)
ax[0].grid(axis="y", color="#e6e6e6", lw=0.6)
for nome, cor, dy in [("D", AZUL, -6), ("C", LARANJA, 4)]:
    c = pl[nome].sum(0).reshape(7, 48).mean(0)
    ax[1].plot(horas, c, color=cor, lw=2, label={"D": "D: located only", "C": "C: corrected"}[nome])
    ax[1].annotate(nome, (horas[-1], c[-1]), xytext=(4, dy), textcoords="offset points", color=TXT, fontsize=9)
ax[1].set_xlabel("hour of day"); ax[1].set_ylabel("ambulances on duty (mean)")
ax[1].set_xticks(range(0, 25, 6)); ax[1].legend(frameon=False, loc="upper left")
ax[1].grid(axis="y", color="#e6e6e6", lw=0.6)
for a, l in zip(ax, "ab"):
    a.set_title(f"({l})", loc="left", fontsize=9, color=TXT)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_perfil.pdf")

# fronteira custo x cobertura
import json
fr = json.load(open("resultados_rio_v2_fronteira.json"))
bs = [0.5, 0.3, 0.2, 0.1, 0.05, 0.01]
fig, ax = plt.subplots(figsize=(4.6, 3.0))
for nome, cor, rot in [("D", AZUL, "D: located only"), ("C", LARANJA, "C: corrected")]:
    h = [fr[f"beta={b}|{nome}"]["horas"] / 1000 for b in bs]
    y = [100 * fr[f"beta={b}|{nome}"]["frac_ate_15min"] for b in bs]
    ax.plot(h, y, color=cor, lw=2, marker="o", ms=4, label=rot)
for b in [0.5, 0.3, 0.1, 0.01]:
    for nome, dy in [("C", 6)]:
        s = fr[f"beta={b}|{nome}"]
        ax.annotate(f"$\\beta$={b:g}", (s["horas"] / 1000, 100 * s["frac_ate_15min"]),
                    xytext=(5, -9), textcoords="offset points", fontsize=7, color=TXT2)
ax.set_xlabel("ambulance-hours per week (thousands)")
ax.set_ylabel("calls reached within 15 min (%)")
ax.grid(axis="y", color="#e6e6e6", lw=0.6)
ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(f"{OUT}/fig_fronteira.pdf")

# mapa
ev = rd.eventos()
blat, blon = rd.bases()
R = len(blat)
hD, hC = pl["D"].sum(1), pl["C"].sum(1)
defi = np.where(hC > 0, 1 - hD / np.maximum(hC, 1), 0)
cmap = LinearSegmentedColormap.from_list("azul", ["#cce3fd", "#84b9f3", "#257de0", "#1757ac", "#0e3d7e"])
rng = np.random.default_rng(0)
amostra = rng.choice(len(ev), 40000, replace=False)
e = ev.iloc[amostra]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
sc = ax.scatter(e.lon * rd.KX, e.lat, c=defi[e.r.to_numpy()], cmap=cmap, s=1.2, lw=0,
                vmin=0, vmax=defi.max(), rasterized=True)
ax.scatter(blon * rd.KX, blat, s=14, facecolor="white", edgecolor=TXT, lw=0.8, zorder=3)
ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
# barra de escala de 10 km (1 grau de latitude = 111,32 km)
x0 = (blon.max() - 0.02) * rd.KX - 10 / rd.KM_GRAU
y0 = blat.min() - 0.03
ax.plot([x0, x0 + 10 / rd.KM_GRAU], [y0, y0], color=TXT, lw=1.5)
ax.text(x0 + 5 / rd.KM_GRAU, y0 + 0.006, "10 km", ha="center", fontsize=7, color=TXT)
# regiao W (base mais a oeste) e limite da zona oeste usada nos cenarios
from rio_v2_exp import ZONA_OESTE_LON
iw = 8
ax.annotate("W", (blon[iw] * rd.KX, blat[iw]), xytext=(-9, 4), textcoords="offset points",
            fontsize=8, color=TXT, fontweight="bold")
ax.axvline(ZONA_OESTE_LON * rd.KX, color=TXT2, lw=0.8, ls="--")
ax.text(ZONA_OESTE_LON * rd.KX - 0.004, blat.max() + 0.01, "west zone", ha="right", fontsize=7, color=TXT2)
for s_ in ax.spines.values():
    s_.set_visible(False)
cb = fig.colorbar(sc, ax=ax, shrink=0.8, pad=0.01)
cb.set_label("ambulance-hour deficit of plan D relative to C")
cb.outline.set_visible(False)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_mapa.pdf", dpi=300)
print("deficit por regiao: min %.3f mediana %.3f max %.3f" % (defi.min(), np.median(defi), defi.max()))
