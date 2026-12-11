"""Gera as tabelas e as macros numericas do manuscrito v2 a partir dos JSONs (rodada 2).

Saidas: ../paper/v2/numeros.tex (macros \\nXxx) e ../paper/v2/tab_*.tex.
Regra do projeto: nenhum numero entra no texto sem passar por aqui.
"""
import json
import numpy as np
import rio_v2_dados as rd

import os
OUT = os.environ.get("SAIDA", "../paper/v2")
os.makedirs(OUT, exist_ok=True)
REGIAO_FIXA = 8   # regiao de menor cobertura em todos os planos do caso base (conferido abaixo)


def _fixa(o):
    """Troca a 'pior regiao' (minimo de cada plano) pela cobertura da regiao fixa, para que
    a mesma regiao seja comparada entre planos (pedido dos pareceristas externos)."""
    if isinstance(o, dict):
        if "frac_regiao" in o and "pior_regiao_frac_ate_15min" in o:
            o["pior_regiao_frac_ate_15min"] = o["frac_regiao"][REGIAO_FIXA]
        for v in o.values():
            _fixa(v)
    elif isinstance(o, list):
        for v in o:
            _fixa(v)
    return o


J = lambda n: _fixa(json.load(open(f"resultados_{n}.json", encoding="utf-8")))
pr, se, ce, sv, de, fr = (J("rio_v2_principal"), J("rio_v2_sens"), J("rio_v2_cenarios"),
                          J("rio_v2_suav"), J("rio_v2_delta"), J("rio_v2_fronteira"))
pa, ap = J("rio_v2_pares"), J("rio_v2_apertado")
m4s, m4a, pt, esp = J("modelo4_S"), J("modelo4_S_76x168x104"), J("perm_mnar_tipo"), J("esparsidade_rio")
ch, vn, vo, di = J("chicago"), J("validacao_natural"), J("validacao_natural_oos"), J("rio_v2_dispersao")

mac = {}
from decimal import Decimal, ROUND_HALF_UP


def _arred(x, d):
    """Arredonda metade para cima (15.536,5 -> 15.537), como o leitor espera."""
    return Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)


f = lambda x, d=1: f"{_arred(x, d):,.{d}f}".replace(",", "{,}")
pct = lambda x, d=1: f"{_arred(100 * x, d):.{d}f}"
put = lambda k, v: mac.__setitem__(k, v)

pb = pr["por_base"]
D, C = pb["D"], pb["C"]
put("nCallsD", f(pr["nivel"]["D"], 0)); put("nCallsC", f(pr["nivel"]["C"], 0))
put("nHorasD", f(D["horas"], 0)); put("nHorasC", f(C["horas"], 0))
put("nDefHoras", pct(1 - D["horas"] / C["horas"]))
put("nPicoD", str(D["pico"])); put("nPicoC", str(C["pico"]))
put("nUtilD", pct(D["utilizacao"], 0)); put("nUtilC", pct(C["utilizacao"], 0))
put("nDefTurnos", pct(1 - pb["D_turnos"]["horas"] / pb["C_turnos"]["horas"]))
put("nQuinzeD", pct(D["frac_ate_15min"])); put("nQuinzeC", pct(C["frac_ate_15min"]))
put("nPiorD", pct(D["pior_regiao_frac_ate_15min"])); put("nPiorC", pct(C["pior_regiao_frac_ate_15min"]))
put("nNoventaD", f(D["resp_p90_min"])); put("nNoventaC", f(C["resp_p90_min"]))
rD, rC = pr["por_base_reps"]["D"], pr["por_base_reps"]["C"]
put("nRepsD", f"{pct(min(rD))}--{pct(max(rD))}"); put("nRepsC", f"{pct(min(rC))}--{pct(max(rC))}")
put("nDefNoite", pct(pr["deficit_rel_noite"])); put("nDefDia", pct(pr["deficit_rel_dia"]))
put("nParcNoite", pct(pr["parcela_do_deficit_na_noite"], 0))
put("nPNoite", pct(pr["p_noite_chamadas"], 0)); put("nPDia", pct(pr["p_dia_chamadas"], 0))
put("nRegMin", f"{100 * pr['deficit_regiao_min']:.0f}"); put("nRegMax", f"{100 * pr['deficit_regiao_max']:.0f}")
put("nDispMed", f"{di['razao_var_media_mediana']:.2f}"); put("nDispNov", f"{di['razao_var_media_p90']:.2f}")
put("nKgama", f"{di['k_gama']:.1f}")
put("nEspMed", f"{esp['mediana_por_celula']:.0f}"); put("nEspZero", pct(esp["frac_celulas_zero"]))

ev = rd.eventos()
M1 = rd.contagens(ev, 34)
put("nVorMed", f"{np.median(M1):.0f}"); put("nVorZero", pct((M1 == 0).mean()))
M0 = rd.sem_local()
put("nPbar", pct(M0.sum() / (M0.sum() + M1.sum())))
put("nDistMed", f"{np.median(ev.dist):.1f}")


def linha(rot, s, nivel=None):
    cols = [f(nivel, 0) if nivel is not None else "--", f(s["horas"], 0), str(s["pico"]),
            pct(s["utilizacao"], 0), pct(s["frac_ate_15min"]), f(s["resp_p90_min"]),
            pct(s["frac_propria_base"]), pct(s["pior_regiao_frac_ate_15min"])]
    return f"{rot} & " + " & ".join(cols) + " \\\\"


nomes = {"D": "D: located calls only", "G": "G: one global factor $1/(1-\\bar p)$",
         "C": "C: model correction $1/(1-\\hat p_{c,t})$", "P": "P: population allocation",
         "D_turnos": "D, 12-hour shifts", "C_turnos": "C, 12-hour shifts"}
rows = []
r11 = J("rio_v2_r11")
for painel, fonte, pre in [(r"\multicolumn{9}{l}{\emph{per-base target $\beta=5\%$}} \\", pb, ""),
                           (r"\multicolumn{9}{l}{\emph{per-base target $\beta=20\%$}} \\", r11, "base20|")]:
    if pre:
        rows.append("\\midrule")
    rows.append(painel)
    for m in ["D", "G", "C", "P", "D_turnos", "C_turnos"]:
        rows.append(linha(nomes[m], fonte[pre + m], pr["nivel"][m.split("_")[0]]))
open(f"{OUT}/tab_planos.tex", "w").write("\n".join(rows) + "\n")

rows = []


def rob(rot, kD, kC):
    d, c = se[kD], se[kC]
    d2, c2 = r11["sens20|" + kD], r11["sens20|" + kC]
    rows.append(f"{rot} & {pct(1 - d['horas'] / c['horas'])} & {pct(d['frac_ate_15min'])} & {pct(c['frac_ate_15min'])} & "
                f"{pct(1 - d2['horas'] / c2['horas'])} & {pct(d2['frac_ate_15min'])} & {pct(c2['frac_ate_15min'])} \\\\")


r11 = J("rio_v2_r11")
r11["sens20|tau=1.0|D"], r11["sens20|tau=1.0|C"] = r11["base20|D"], r11["base20|C"]
for tau in [0.75, 1.0, 1.5, 2.0, 3.0]:
    rob(f"mean busy time {tau:g} h", f"tau={tau}|D", f"tau={tau}|C")
rows.append("\\midrule")
rob("lognormal busy time (CV 0.5)", "dist=lognorm|D", "dist=lognorm|C")
rob("deterministic busy time", "dist=det|D", "dist=det|C")
rob("pointwise stationary rule", "regra=psa|D", "regra=psa|C")
rob("overdispersed demand (Poisson--gamma)", "poisson_gama|D", "poisson_gama|C")
open(f"{OUT}/tab_robustez.tex", "w").write("\n".join(rows) + "\n")
gaps = [1 - se[f"{k}|D"]["horas"] / se[f"{k}|C"]["horas"] for k in
        ["tau=0.75", "tau=1.0", "tau=1.5", "tau=2.0", "tau=3.0", "dist=lognorm", "dist=det", "regra=psa"]]
put("nRobMin", f"{100 * min(gaps):.0f}"); put("nRobMax", f"{100 * max(gaps):.0f}")
put("nTauTresD", pct(se["tau=3.0|D"]["frac_ate_15min"])); put("nTauTresC", pct(se["tau=3.0|C"]["frac_ate_15min"]))

rows = []
for b in [0.01, 0.05, 0.1, 0.2, 0.3, 0.5]:
    d, c = fr[f"beta={b}|D"], fr[f"beta={b}|C"]
    rows.append(f"{b:g} & {f(d['horas'], 0)} & {d['pico']} & {pct(d['frac_ate_15min'])} & "
                f"{f(c['horas'], 0)} & {c['pico']} & {pct(c['frac_ate_15min'])} \\\\")
open(f"{OUT}/tab_fronteira.tex", "w").write("\n".join(rows) + "\n")
for b, tag in [(0.2, "Dois"), (0.3, "Tres")]:
    d, c = fr[f"beta={b}|D"], fr[f"beta={b}|C"]
    put(f"nFr{tag}PicoD", str(d["pico"])); put(f"nFr{tag}PicoC", str(c["pico"]))
    put(f"nFr{tag}D", pct(d["frac_ate_15min"])); put(f"nFr{tag}C", pct(c["frac_ate_15min"]))
    put(f"nFr{tag}PiorD", pct(d["pior_regiao_frac_ate_15min"])); put(f"nFr{tag}PiorC", pct(c["pior_regiao_frac_ate_15min"]))
bs = [0.5, 0.3, 0.2, 0.1, 0.05, 0.01]
hc = np.array([fr[f"beta={b}|C"]["horas"] for b in bs])
yc = np.array([fr[f"beta={b}|C"]["frac_ate_15min"] for b in bs])
dif = [abs(fr[f"beta={b}|D"]["frac_ate_15min"] - np.interp(fr[f"beta={b}|D"]["horas"], hc, yc))
       for b in [0.3, 0.2, 0.1, 0.05, 0.01]]
put("nFrDifMax", pct(max(dif)))

rows = []
for dp in [0.0, 0.5, 1.0]:
    cells = []
    for dv in [0.0, 0.5, 1.0]:
        s = de[f"por_base|plano={dp}|verdade={dv}"]
        cells.append(f"{pct(s['frac_ate_15min'])} ({pct(s['pior_regiao_frac_ate_15min'])})")
    h = de[f"por_base|plano={dp}|verdade=0.0"]["horas"]
    rows.append(f"{dp:g} & {f(h, 0)} & " + " & ".join(cells) + " \\\\")
open(f"{OUT}/tab_delta.tex", "w").write("\n".join(rows) + "\n")

rows = []
for k in [2.0, 3.0]:
    rows.append(f"\\multicolumn{{4}}{{l}}{{\\emph{{Odds of a missing location $\\times{k:g}$ in the west zone}}}} \\\\")
    for m in "DCP":
        s = ce[f"oeste_k={k}|por_base|{m}"]
        rows.append(f"\\quad plan {m} & {pct(s['frac_ate_15min'])} & {pct(s['frac_propria_base'])} & "
                    f"{pct(s['pior_regiao_frac_ate_15min'])} \\\\")
rows.append("\\multicolumn{4}{l}{\\emph{Odds $\\times3$ in the single most affected region}} \\\\")
for m in "DC":
    s = ce[f"adversarial|por_base|{m}"]
    rows.append(f"\\quad plan {m} & {pct(s['frac_ate_15min'])} & {pct(s['frac_propria_base'])} & "
                f"{pct(s['pior_regiao_frac_ate_15min'])} \\\\")
open(f"{OUT}/tab_alocacao.tex", "w").write("\n".join(rows) + "\n")
put("nOeste", str(ce["n_regioes_oeste"])); put("nAdvAumento", f"{100 * ce['adversarial_aumento']:.0f}")
put("nOesteTresC", pct(ce["oeste_k=3.0|por_base|C"]["frac_ate_15min"]))
put("nOesteTresPiorC", pct(ce["oeste_k=3.0|por_base|C"]["pior_regiao_frac_ate_15min"]))

put("nSuavModo", {"tempo": "adjacent half hours", "espaco": "neighboring regions",
                  "ambos": "neighboring regions and adjacent half hours"}[sv["escolha"]["modo"]])
put("nSuavOmega", f(sv["escolha"]["omega"], 0))
dt = sv["desvio_teste"]
put("nDevC", f(dt["C"], 0)); put("nDevB", f(dt["B"], 0)); put("nDevS", f(dt["S"], 0))
put("nNivelQueda", pct(1 - sv["nivel"]["verdade_2017"] / sv["nivel"]["C"], 0))
sn = J("suav_nivel")
put("nDevNivC", f(sn["C"], 0)); put("nDevNivS", f(sn["S"], 0)); put("nDevNivB", f(sn["B"], 0))
v3 = sn["validacao_tres_melhores"]
put("nValSpread", pct(v3[2] / v3[0] - 1))
for b, tb in [(0.05, "Cinco"), (0.3, "Trinta")]:
    for m in "CBS":
        v = sv["sim"][f"beta={b}|{m}"]
        put(f"nSuav{tb}Q{m}", pct(np.mean([x["frac_ate_15min"] for x in v])))
        put(f"nSuav{tb}H{m}", f(v[0]["horas"], 0)); put(f"nSuav{tb}Pico{m}", str(v[0]["pico"]))

# orcamentos iguais
rows = []
difs = []
for bD in [0.05, 0.1, 0.2, 0.3]:
    e = pa[f"bD={bD}"]
    qd = np.mean([x["frac_ate_15min"] for x in e["D"]]); qc = np.mean([x["frac_ate_15min"] for x in e["C"]])
    wd = np.mean([x["pior_regiao_frac_ate_15min"] for x in e["D"]]); wc = np.mean([x["pior_regiao_frac_ate_15min"] for x in e["C"]])
    difs.append(qc - qd)
    rows.append(f"{f(e['D'][0]['horas'], 0)} & {bD:g} & {e['D'][0]['pico']} & {pct(qd)} & {pct(wd)} & "
                f"{e['beta_C']:.3f} & {e['C'][0]['pico']} & {pct(qc)} & {pct(wc)} \\\\")
pa2 = J("rio_v2_pares_tau2")
rows.append("\\midrule")
rows.append("\\multicolumn{9}{l}{\\emph{Mean busy time 2 h}} \\\\")
difs2 = []
for bD in [0.05, 0.1, 0.2, 0.3]:
    e = pa2[f"bD={bD}"]
    qd = np.mean([x["frac_ate_15min"] for x in e["D"]]); qc = np.mean([x["frac_ate_15min"] for x in e["C"]])
    wd = np.mean([x["pior_regiao_frac_ate_15min"] for x in e["D"]]); wc = np.mean([x["pior_regiao_frac_ate_15min"] for x in e["C"]])
    difs2.append(qc - qd)
    rows.append(f"{f(e['D'][0]['horas'], 0)} & {bD:g} & {e['D'][0]['pico']} & {pct(qd)} & {pct(wd)} & "
                f"{e['beta_C']:.3f} & {e['C'][0]['pico']} & {pct(qc)} & {pct(wc)} \\\\")
open(f"{OUT}/tab_pares.tex", "w").write("\n".join(rows) + "\n")
put("nParDifMin", pct(min(difs))); put("nParDifMax", pct(max(difs)))
put("nParDoisMin", pct(min(difs2))); put("nParDoisMax", pct(max(difs2)))
f2 = J("rio_v2_fronteira_tau2")
for b, tag in [(0.2, "Dois"), (0.3, "Tres")]:
    d, c = f2[f"beta={b}|D"], f2[f"beta={b}|C"]
    put(f"nFtDois{tag}D", pct(d["frac_ate_15min"])); put(f"nFtDois{tag}C", pct(c["frac_ate_15min"]))
    put(f"nFtDois{tag}PicoD", str(d["pico"])); put(f"nFtDois{tag}PicoC", str(c["pico"]))
put("nFtDoisFilaD", pct(f2["beta=0.3|D"]["frac_fila"]))
put("nFilaCinqD", pct(fr["beta=0.5|D"]["frac_fila"], 0)); put("nFilaCinqC", pct(fr["beta=0.5|C"]["frac_fila"], 0))

# meta apertada
A = lambda k: ap[k]
put("nApDzeroVzero", pct(A("delta|plano=0.0|verdade=0.0")["frac_ate_15min"]))
put("nApDumVzero", pct(A("delta|plano=1.0|verdade=0.0")["frac_ate_15min"]))
put("nApDzeroVum", pct(A("delta|plano=0.0|verdade=1.0")["frac_ate_15min"]))
put("nApDumVum", pct(A("delta|plano=1.0|verdade=1.0")["frac_ate_15min"]))
rows = []
for dp in [0.0, 0.5, 1.0]:
    cells = [f"{pct(A(f'delta|plano={dp}|verdade={dv}')['frac_ate_15min'])} ({pct(A(f'delta|plano={dp}|verdade={dv}')['pior_regiao_frac_ate_15min'])})"
             for dv in [0.0, 0.5, 1.0]]
    rows.append(f"{dp:g} & {f(A(f'delta|plano={dp}|verdade=0.0')['horas'], 0)} & " + " & ".join(cells) + " \\\\")
open(f"{OUT}/tab_delta_apertado.tex", "w").write("\n".join(rows) + "\n")
rows = []
REG = 8   # regiao de menor cobertura, a mesma em todos os planos e sementes (ver principal)
rotulos = [("D", "plan D"), ("C", "plan C"), ("P", "plan P"), ("oraculo", "plan from the true demand")]
cenas = [("oeste", 3.0, "west zone, odds $\\times3$"), ("oeste", 5.0, "west zone, odds $\\times5$")]
for grupo, kk, titulo in cenas + [("periferia", 5.0, "periphery, odds $\\times5$")]:
    sh = ce[f"parcela_{grupo}_k={kk}"]
    rows.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{titulo}: {pct(sh[0], 0)}\\% of calls without location inside, "
                f"{pct(sh[1], 0)}\\% outside}}}} \\\\")
    for m, rot in rotulos:
        b5 = ce[f"{grupo}_k={kk}|por_base|{m}"]; b30 = A(f"{grupo}_k={kk}|{m}")
        rows.append(f"\\quad {rot} & {f(b5['horas'], 0)} & {pct(b5['frac_ate_15min'])} & {pct(b5['frac_regiao'][REG])} & "
                    f"{f(b30['horas'], 0)} & {pct(b30['frac_ate_15min'])} & {pct(b30['frac_regiao'][REG])} \\\\")
open(f"{OUT}/tab_mnar.tex", "w").write("\n".join(rows) + "\n")
put("nParcBase", pct(ce["parcela_base"][0], 0))
# viagem
vi = J("rio_v2_viagem")
rows = []
for rot, chave in [("30 km/h (base case)", "base"), ("20 km/h", "vel20"), ("40 km/h", "vel40"),
                   ("1.5$\\times$ faster from midnight to 6 a.m.", "noite1.5")]:
    cel = []
    for b in [0.2, 0.3]:
        d_, c_ = vi[f"beta={b}|{chave}|D"], vi[f"beta={b}|{chave}|C"]
        cel += [pct(d_["frac_ate_15min"]), pct(c_["frac_ate_15min"])]
    rows.append(f"{rot} & " + " & ".join(cel) + " \\\\")
open(f"{OUT}/tab_viagem.tex", "w").write("\n".join(rows) + "\n")
gv = [vi[f"beta=0.3|{k}|C"]["frac_ate_15min"] - vi[f"beta=0.3|{k}|D"]["frac_ate_15min"] for k in ["base", "vel20", "vel40", "noite1.5"]]
put("nViagemMin", pct(min(gv))); put("nViagemMax", pct(max(gv)))
# turnos na meta apertada, prioridades agrupadas, delta fino
t30 = J("rio_v2_turnos30")
put("nTurTrintaD", pct(t30["D"]["frac_ate_15min"])); put("nTurTrintaC", pct(t30["C"]["frac_ate_15min"]))
put("nTurTrintaHD", f(t30["D"]["horas"], 0)); put("nTurTrintaHC", f(t30["C"]["horas"], 0))
pa_ = J("rio_v2_prioridade_agrupada")
put("nAgrupDif", pct(max(abs(pa_[k]["horas_Cagrup"] / pa_[k]["horas_C"] - 1) for k in ["beta=0.05", "beta=0.3"]), 2))
dfn = J("rio_v2_delta_fino")
certos = [dfn[f"delta={d}|plano_certo"]["frac_ate_15min"] for d in [0.0, 0.25, 0.5, 0.75, 1.0]]
put("nDfCertoMin", pct(min(certos))); put("nDfCertoMax", pct(max(certos)))
put("nDfPerdaD", pct(max(dfn[f"delta={d}|plano_certo"]["frac_ate_15min"] - dfn[f"delta={d}|plano_D"]["frac_ate_15min"] for d in [0.25, 0.5, 0.75, 1.0])))
put("nDfHorasExtraC", pct(dfn["delta=0.0|plano_C"]["horas"] / dfn["delta=0.0|plano_certo"]["horas"] - 1, 0))
sds = [v["sd_frac_ate_15min"] for v in pr["por_base"].values()]
put("nSdMax", pct(max(sds), 2))
# DP entre sementes nas metas ate 30% (fronteiras, velocidades, delta, cenarios apertados)
sdt = []
for nome in ["rio_v2_fronteira", "rio_v2_fronteira_tau2", "rio_v2_viagem", "rio_v2_delta_fino", "rio_v2_apertado"]:
    for k, v in J(nome).items():
        if isinstance(v, dict) and "sd_frac_ate_15min" in v and not any(x in k for x in ["beta=0.5", "beta=0.7"]):
            sdt.append(v["sd_frac_ate_15min"])
put("nSdMaxApertado", pct(max(sdt), 1))
# segunda regiao ocidental (base 6): a mais baixa do plano D em beta = 30%
_f30D, _f30C = fr["beta=0.3|D"]["frac_regiao"], fr["beta=0.3|C"]["frac_regiao"]
assert int(np.nanargmin(np.array(_f30D, float))) == 6
put("nRegSeisD", pct(_f30D[6])); put("nRegSeisC", pct(_f30C[6]))
put("nApOesteCincoC", pct(A("oeste_k=5.0|C")["frac_ate_15min"]))
put("nApOesteCincoO", pct(A("oeste_k=5.0|oraculo")["frac_ate_15min"]))
put("nApOesteCincoPiorC", pct(A("oeste_k=5.0|C")["pior_regiao_frac_ate_15min"]))
put("nApOesteCincoPiorO", pct(A("oeste_k=5.0|oraculo")["pior_regiao_frac_ate_15min"]))
put("nApOesteTresC", pct(A("oeste_k=3.0|C")["frac_ate_15min"]))
put("nApOesteTresO", pct(A("oeste_k=3.0|oraculo")["frac_ate_15min"]))
put("nDeltaMais", pct(D["horas"] and C["horas"] / D["horas"] - 1))
_pl = np.load("rio_v2_planos.npz")
_T = 48
_idx = lambda h: np.concatenate([g * _T + h for g in range(7)])
put("nGnoite", f(0.5 * (_pl["C"].sum(0) - _pl["G"].sum(0))[_idx(np.r_[0:12])].sum(), 0))
put("nGdia", f(0.5 * (_pl["G"].sum(0) - _pl["C"].sum(0))[_idx(np.r_[16:40])].sum(), 0))
_pr = {r_ for m in "DGCP" for r_ in (pb[m]["pior_regiao"] if isinstance(pb[m]["pior_regiao"], list) else [pb[m]["pior_regiao"]])}
put("nPiorRegiaoMesma", "yes" if len(_pr) == 1 else "no")
assert _pr == {8}, _pr

put("nMfourEssSmall", f"{np.mean([x['ess_mediana'] for x in m4s['S']['30']]):.0f}")
put("nMfourEssArt", f"{np.mean([x['ess_mediana'] for x in m4a['S']['30']]):.0f}")
put("nMfourDifArt", pct(np.mean(m4a["dif_rel_media_vs_Smax_S30"])))
put("nMfourDifArtMax", f"{100 * max(m4a['dif_rel_max_vs_Smax_S30']):.0f}")
put("nMfourDifSmall", pct(np.mean(m4s["dif_rel_media_vs_Smax_S30"])))
put("nPermDev", f(pt["deviance_observada"], 0)); put("nPermEstratos", str(pt["estratos"]))
put("nPermPerm", str(pt["permutacoes"]))
z = ch["teste_MNAR_p_depende_zona"]
put("nChiPmin", pct(z["p_min"])); put("nChiPmax", pct(z["p_max"]))
put("nChiPglobal", pct(ch["p_global"])); put("nChiFaltantes", f(vn[0]["n_faltantes"], 0))
put("nChiRotulo", pct(vn[0]["frac_faltantes_com_rotulo"], 2))
put("nChiTVmodelo", f"{vn[0]['TV_modelo_lambda_t']:.3f}"); put("nChiTVunif", f"{vn[0]['TV_uniforme']:.3f}")
put("nChiTVsegunda", f"{vo[0]['TV_modelo']:.3f}"); put("nChiTVajust", f"{vo[0]['TV_ajustado_MNAR_oos_por_hora']:.3f}")
put("nChiDevTipoMin", f(min(v["deviance_zona"] for v in pt["por_tipo"].values()), 0))
put("nChiPhoraMin", pct(ch["p_por_hora_min"])); put("nChiPhoraMax", pct(ch["p_por_hora_max"]))


# MNAR: distancia ao plano-oraculo, nas duas metas
gq, gp = [], []
for kk in [3.0, 5.0]:
    o5, c5 = ce[f"oeste_k={kk}|por_base|oraculo"], ce[f"oeste_k={kk}|por_base|C"]
    o30, c30 = ap[f"oeste_k={kk}|oraculo"], ap[f"oeste_k={kk}|C"]
    for o, c in [(o5, c5), (o30, c30)]:
        # diferencas entre os valores ja arredondados da Tabela 6, para o leitor conferir
        r1 = lambda x: round(100 * x, 1)
        gq.append(r1(o["frac_ate_15min"]) - r1(c["frac_ate_15min"]))
        gp.append(r1(o["pior_regiao_frac_ate_15min"]) - r1(c["pior_regiao_frac_ate_15min"]))
put("nMnarMinQ", f"{min(gq):.1f}"); put("nMnarMaxQ", f"{max(gq):.1f}"); put("nMnarMaxP", f"{max(gp):.1f}")
put("nApOesteCincoHO", f(ap["oeste_k=5.0|oraculo"]["horas"], 0)); put("nApOesteCincoHC", f(ap["oeste_k=5.0|C"]["horas"], 0))
# desvio-padrao pareado das diferencas C - D nos orcamentos iguais
sdp = []
for pp in (pa, pa2):
    for bD in [0.05, 0.1, 0.2, 0.3]:
        e = pp[f"bD={bD}"]
        dd = np.array([c_["frac_ate_15min"] - d_["frac_ate_15min"] for c_, d_ in zip(e["C"], e["D"])])
        sdp.append(dd.std(ddof=1))
put("nParSdMax", pct(max(sdp), 2))
# composicao por prioridade das chamadas sem local e das localizadas
M0c = rd.sem_local().sum(1)
M1c = M1.sum((1, 2))
for c_, nome in enumerate(["Zero", "Um", "Dois"]):
    put(f"nPrioSem{nome}", pct(M0c[c_] / M0c.sum(), 0)); put(f"nPrioCom{nome}", pct(M1c[c_] / M1c.sum(), 0))
    put(f"nPPrio{nome}", pct(M0c[c_] / (M0c[c_] + M1c[c_]), 0))

# --- rodada 4 dos pareceres externos: alocacao proporcional, orcamento fixo, despacho duplo, retorno
r9, r9b = J("rio_v2_r9"), J("rio_v2_r9b")
q = lambda o: o["frac_ate_15min"]
w = lambda o: o["frac_regiao"][REGIAO_FIXA]
r1 = lambda x: float(_arred(100 * x, 1))
r10 = J("rio_v2_r10")
pior = lambda o: min(o["frac_regiao"])
linhas, gper, gpro, gsem = [], [], [], []
for tau_, suf in [(1, ""), (2, "_tau2")]:
    for bb in [0.2, 0.3]:
        e = {m: (r9b[f"perbase{suf}|beta={bb}|{m}"], r10[f"piso|tau={float(tau_)}|beta={bb}|{m}"],
                 r9b[f"proporcional{suf}|beta={bb}|{m}"]) for m in "DC"}
        gper.append(r1(q(e["C"][0])) - r1(q(e["D"][0]))); gpro.append(r1(q(e["C"][1])) - r1(q(e["D"][1])))
        gsem.append(r1(q(e["C"][2])) - r1(q(e["D"][2])))
        cel = [f"{pct(q(e[m][k]))} ({pct(pior(e[m][k]), 0)})" for k in (0, 1, 2) for m in "DC"]
        linhas.append(" & ".join([f"{tau_}", f"{int(100 * bb)}\\%"] + cel) + r" \\")
open(f"{OUT}/tab_proporcional.tex", "w").write("\n".join(linhas) + "\n")
put("nPisoGapMin", f"{min(gpro):.1f}"); put("nPisoGapMax", f"{max(gpro):.1f}")
put("nPerGapMin", f"{min(gper):.1f}"); put("nPerGapMax", f"{max(gper):.1f}")
put("nSemGapMin", f"{min(gsem):.1f}"); put("nSemGapMax", f"{max(gsem):.1f}")
for bb, nm in [(0.2, "Vinte"), (0.3, "Trinta")]:
    put(f"nSem{nm}D", pct(q(r9b[f"proporcional|beta={bb}|D"]))); put(f"nSem{nm}C", pct(q(r9b[f"proporcional|beta={bb}|C"])))
put("nSemHorasMenos", f(r9b["perbase|beta=0.3|C"]["horas"] - r9b["perbase|beta=0.3|D"]["horas"], 0))
# perda com beta = 30% nas duas regras e nos dois tempos de ocupacao
g30 = [x for i, x in enumerate(gper + gpro) if i % 2 == 1]
put("nTrintaGapMin", f"{_arred(min(g30), 0)}"); put("nTrintaGapMax", f"{_arred(max(g30), 0)}")
put("nTodosGapMin", f"{min(gper + gpro):.1f}"); put("nTodosGapMax", f"{max(gper + gpro):.1f}")
put("nValB", f(sv["desvio_validacao"]["B"], 0))
put("nValS", f(sv["desvio_validacao"][f"{sv['escolha']['modo']}|{sv['escolha']['omega']}"], 0))
put("nPisoTresD", pct(q(r10["piso|tau=1.0|beta=0.3|D"]))); put("nPisoTresC", pct(q(r10["piso|tau=1.0|beta=0.3|C"])))
put("nPisoDoisTresD", pct(q(r10["piso|tau=2.0|beta=0.3|D"]))); put("nPisoDoisTresC", pct(q(r10["piso|tau=2.0|beta=0.3|C"])))
put("nSemPisoMin", pct(min(pior(r9b[k]) for k in r9b if k.startswith("proporcional")), 0))
put("nSemPisoMax", pct(max(pior(r9b[k]) for k in r9b if k.startswith("proporcional")), 0))
put("nPerPiorMin", pct(min(pior(r9b[k]) for k in r9b if k.startswith("perbase")), 0))
# G contra C de madrugada (regra por base, beta = 30%)
for m in "GC":
    put(f"nNoite{m}", pct(r9b[f"perbase|beta=0.3|{m}"]["frac_ate_15min_madrugada"]))
    put(f"nDiaTrinta{m}", pct(r9b[f"perbase|beta=0.3|{m}"]["frac_ate_15min_dia"]))
    put(f"nQTrinta{m}", pct(q(r9b[f"perbase|beta=0.3|{m}"])))
# cobertura que o planejador espera (plano D sob a demanda D)
put("nCrerTresD", pct(q(r10["acreditada|beta=0.3|D_sob_D"]))); put("nCrerCincoD", pct(q(r10["acreditada|beta=0.05|D_sob_D"])))
# planos refeitos para a demanda de despacho de cada cenario (beta = 30%)
for nome, mac_ in [("dL=1|dU=0.5", "Meio"), ("dL=0.85|dU=0.5", "Ambos"), ("dL=0.7|dU=0", "Baixo"), ("dL=1|dU=0.5noite,1dia", "Noite")]:
    o = r10[f"refeito|{nome}|refeito"]
    put(f"nRef{mac_}H", f(o["horas"], 0)); put(f"nRef{mac_}Q", pct(q(o)))
    put(f"nRef{mac_}QD", pct(q(r10[f"refeito|{nome}|D"]))); put(f"nRef{mac_}QC", pct(q(r10[f"refeito|{nome}|C"])))
put("nHorasTresD", f(r10["refeito|dL=1|dU=0.5|D"]["horas"], 0)); put("nHorasTresC", f(r10["refeito|dL=1|dU=0.5|C"]["horas"], 0))
# mesmo orcamento: frota fixa por meia hora (com piso) e horas iguais (beta = 30%)
nomes = {"base": "location-independent", "oeste5": "west zone, odds 5", "periferia5": "periphery, odds 5"}
lin = []
for cen in ["base", "oeste5", "periferia5"]:
    cel = []
    for m in ["D", "C", "P", "verdade"]:
        o = r10[f"frota_fixa_piso|{cen}|{m}"]
        cel.append(f"{pct(q(o))} ({pct(w(o), 0)}, {pct(pior(o), 0)})")
    lin.append(f"{nomes[cen]} & same fleet & {f(r10[f'frota_fixa_piso|{cen}|C']['horas'], 0)} & " + " & ".join(cel) + r" \\")
    if cen != "base":
        cel = []
        for m in ["D", "C", "P", "verdade"]:
            o = r9[f"horas_mnar|{cen}|{m}"]
            cel.append(f"{pct(q(o))} ({pct(w(o), 0)}, {pct(pior(o), 0)})")
        lin.append(f" & same hours & {f(r9[f'horas_mnar|{cen}|verdade']['horas'], 0)} & " + " & ".join(cel) + r" \\")
open(f"{OUT}/tab_orcamento.tex", "w").write("\n".join(lin) + "\n")
gff = [r1(q(r10[f"frota_fixa_piso|{c_}|verdade"])) - r1(q(r10[f"frota_fixa_piso|{c_}|C"])) for c_ in ["oeste5", "periferia5"]]
ghm = [r1(q(r9[f"horas_mnar|{c_}|verdade"])) - r1(q(r9[f"horas_mnar|{c_}|C"])) for c_ in ["oeste5", "periferia5"]]
put("nFixaGapMin", f"{min(gff):.1f}"); put("nFixaGapMax", f"{max(gff):.1f}")
put("nHmGapMin", f"{min(ghm):.1f}"); put("nHmGapMax", f"{max(ghm):.1f}")
put("nOrcGapMin", f"{min(gff + ghm):.1f}"); put("nOrcGapMax", f"{max(gff + ghm):.1f}")
put("nFixaBaseDif", f"{abs(r1(q(r10['frota_fixa_piso|base|D'])) - r1(q(r10['frota_fixa_piso|base|C']))):.1f}")
# despacho duplo: diferenca C - D
gd = [r1(q(r9[f"despacho2|dL={a}|dU={b}|C"])) - r1(q(r9[f"despacho2|dL={a}|dU={b}|D"]))
      for a in [0.7, 0.85, 1.0] for b in [0.0, 0.5, 1.0]]
put("nDuploMin", f"{min(gd):.1f}"); put("nDuploMax", f"{max(gd):.1f}")
put("nDuploBaixoD", pct(q(r9["despacho2|dL=0.7|dU=0.0|D"]))); put("nDuploBaixoC", pct(q(r9["despacho2|dL=0.7|dU=0.0|C"])))
# viagem de volta
for bb, nm in [(0.2, "Dois"), (0.3, "Tres")]:
    put(f"nRet{nm}D", pct(q(r9[f"retorno|beta={bb}|D"]))); put(f"nRet{nm}C", pct(q(r9[f"retorno|beta={bb}|C"])))
# instabilidade com beta = 50% e tau = 2 h
ft2 = J("rio_v2_fronteira_tau2")
put("nCinqDoisUtD", f"{ft2['beta=0.5|D']['utilizacao']:.2f}"); put("nCinqDoisUtC", f"{ft2['beta=0.5|C']['utilizacao']:.2f}")
put("nCinqDoisFilaC", pct(ft2["beta=0.5|C"]["frac_fila"], 0))
vf = json.load(open("resultados_verifica_v2.json", encoding="utf-8"))
put("nMMcSim", f"{vf['sim_frac_fila_longa_media']:.3f}"); put("nMMcTeo", f"{vf['erlangC_teorico']:.3f}")

# --- rodada 6: linha de base com beta = 20%, mecanismo, frota plana, limiares, mascaramento refeito
b20 = r11
put("nBvHD", f(b20["base20|D"]["horas"], 0)); put("nBvHC", f(b20["base20|C"]["horas"], 0))
put("nBvDef", pct(1 - b20["base20|D"]["horas"] / b20["base20|C"]["horas"]))
put("nBvNoite", pct(b20["base20|deficit_noite"])); put("nBvDia", pct(b20["base20|deficit_dia"]))
put("nBvPicoD", str(b20["base20|D"]["pico"])); put("nBvPicoC", str(b20["base20|C"]["pico"]))
put("nBvQD", pct(q(b20["base20|D"]))); put("nBvQC", pct(q(b20["base20|C"])))
put("nBvWD", pct(w(b20["base20|D"]))); put("nBvWC", pct(w(b20["base20|C"])))
put("nBvTurD", pct(q(b20["base20|D_turnos"]))); put("nBvTurC", pct(q(b20["base20|C_turnos"])))
put("nBvQG", pct(q(b20["base20|G"]))); put("nBvQP", pct(q(b20["base20|P"])))
put("nBvWP", pct(w(b20["base20|P"])))
put("nUmaVinteD", pct(b20["uma|beta=0.2|D"], 0)); put("nUmaVinteC", pct(b20["uma|beta=0.2|C"], 0))
put("nUmaTrintaD", pct(b20["uma|beta=0.3|D"], 0)); put("nUmaTrintaC", pct(b20["uma|beta=0.3|C"], 0))
put("nUmaCincoD", pct(b20["uma|beta=0.05|D"], 0)); put("nUmaCincoC", pct(b20["uma|beta=0.05|C"], 0))
gs20 = [r1(q(b20[k.replace("|D", "|C")])) - r1(q(b20[k])) for k in b20 if k.startswith("sens20|") and k.endswith("|D")]
put("nSvGapMin", f"{min(gs20):.1f}"); put("nSvGapMax", f"{max(gs20):.1f}")
# faixa de perdas em todas as condicoes com frota comparavel (beta = 20% e 30%)
fv_ = J("rio_v2_viagem"); t30 = J("rio_v2_turnos30"); ft1 = J("rio_v2_fronteira"); ft2_ = J("rio_v2_fronteira_tau2")
# faixa: todas as condicoes com tempo de ocupacao de 1 h e metas de 20% e 30% (picos de 61 a 75)
faixa, picos = [], []
gap_ = lambda oD, oC: r1(q(oC)) - r1(q(oD))
for bb in ["0.2", "0.3"]:
    faixa.append(gap_(ft1[f"beta={bb}|D"], ft1[f"beta={bb}|C"]))
    picos += [ft1[f"beta={bb}|D"]["pico"], ft1[f"beta={bb}|C"]["pico"]]
    for v_ in ["vel20", "vel40", "noite1.5"]:
        faixa.append(gap_(fv_[f"beta={bb}|{v_}|D"], fv_[f"beta={bb}|{v_}|C"]))
    faixa.append(gap_(r10[f"piso|tau=1.0|beta={bb}|D"], r10[f"piso|tau=1.0|beta={bb}|C"]))
    faixa.append(gap_(r9b[f"proporcional|beta={bb}|D"], r9b[f"proporcional|beta={bb}|C"]))
    faixa.append(gap_(r9[f"retorno|beta={bb}|D"], r9[f"retorno|beta={bb}|C"]))
faixa.append(gap_(b20["base20|D_turnos"], b20["base20|C_turnos"]))
faixa.append(gap_(t30["D"], t30["C"]))
for k in range(2):
    faixa.append(gap_(b20[f"hetero{k}|D"], b20[f"hetero{k}|C"]))
put("nPicoMin", str(min(picos))); put("nPicoMax", str(max(picos)))
put("nFaixaMin", f"{_arred(min(faixa), 0)}"); put("nFaixaMax", f"{_arred(max(faixa), 0)}")
put("nFaixaMinU", f"{min(faixa):.1f}"); put("nFaixaMaxU", f"{max(faixa):.1f}")
put("nGapVinte", f"{r1(q(ft1['beta=0.2|C'])) - r1(q(ft1['beta=0.2|D'])):.1f}"); put("nGapTrinta", f"{r1(q(ft1['beta=0.3|C'])) - r1(q(ft1['beta=0.3|D'])):.1f}")
put("nTurVinteGap", f"{r1(q(b20['base20|C_turnos'])) - r1(q(b20['base20|D_turnos'])):.1f}")
put("nTurTrintaGap", f"{r1(q(t30['C'])) - r1(q(t30['D'])):.1f}")
# caso apertado: limiares, viagem, base propria, velocidade heterogenea
a_D, a_C = b20["apertado|D"], b20["apertado|C"]
for nm, k in [("Dez", "frac_ate_10min"), ("Vinte", "frac_ate_20min"), ("Propria", "frac_propria_base")]:
    put(f"nAp{nm}D", pct(a_D[k])); put(f"nAp{nm}C", pct(a_C[k]))
put("nApViagD", f(a_D["viagem_media_min"])); put("nApViagC", f(a_C["viagem_media_min"]))
gh = [r1(q(b20[f"hetero{k}|C"])) - r1(q(b20[f"hetero{k}|D"])) for k in range(2)]
put("nHetMin", f"{min(gh):.1f}"); put("nHetMax", f"{max(gh):.1f}")
ext = [o["horas_extra_semana"] / o["horas"] for k, o in b20.items() if isinstance(o, dict) and "horas_extra_semana" in o]
put("nExtraMax", pct(max(ext), 1))
# frota plana, definida sem estimativa
put("nPlanaK", str(b20["plana|K"]))
put("nPlanaBaseC", pct(q(b20["plana|base|C"]))); put("nPlanaBaseD", pct(q(b20["plana|base|D"])))
put("nPlanaBaseP", pct(q(b20["plana|base|P"])))
put("nPlanaWC", pct(w(b20["plana|base|C"]))); put("nPlanaWP", pct(w(b20["plana|base|P"])))
gpl = [r1(q(b20[f"plana|{c_}|verdade"])) - r1(q(b20[f"plana|{c_}|C"])) for c_ in ["oeste5", "periferia5"]]
put("nPlanaGapMin", f"{min(gpl):.1f}"); put("nPlanaGapMax", f"{max(gpl):.1f}")
put("nOrcGapMin", f"{min(gff + ghm + gpl):.1f}"); put("nOrcGapMax", f"{max(gff + ghm + gpl):.1f}")
put("nPlanaNoiteC", pct(b20["plana|base|C"]["frac_ate_15min_madrugada"])); put("nPlanaDiaC", pct(b20["plana|base|C"]["frac_ate_15min_dia"]))

# mascaramento com a mesma fracao apagada, cinco sementes por mascara
mk = J("rio_v2_mascara2")
mq = lambda L: float(np.mean([x["frac_ate_15min"] for x in L]))
mfr = lambda L: np.mean([x["frac_regiao"] for x in L], axis=0)
rot = {"aleatorio": "independent of location", "regional": "a random third of the regions, odds 5",
       "oeste": "west zone, odds 5"}
lin, sds = [], []
cheio = mfr(mk["beta=0.3|completo|2017r"])
for mec, nm in [("aleatorio", "Alea"), ("regional", "Reg"), ("oeste", "Oeste")]:
    cel = [pct(np.mean([mk[f"pmedio|{mec}|{k}"] for k in range(5)]), 0) + r"\%"]
    for bb in [0.05, 0.3]:
        for pl in "DC":
            v = [mq(mk[f"beta={bb}|{mec}|{k}|{pl}|2017r"]) for k in range(5)]
            sds.append(np.std(v, ddof=1))
            cel.append(pct(np.mean(v)))
            if bb == 0.3:
                put(f"nMasc{nm}{pl}", pct(np.mean(v)))
                put(f"nMasc{nm}{pl}H", f(np.mean([mk[f"beta=0.3|{mec}|{k}|{pl}|2017r"][0]["horas"] for k in range(5)]), 0))
                put(f"nMasc{nm}{pl}Pior", pct(-np.mean([(mfr(mk[f"beta=0.3|{mec}|{k}|{pl}|2017r"]) - cheio).min() for k in range(5)])))
    for pl in "DC":
        cel.append(f(np.mean([mk[f"beta=0.3|{mec}|{k}|{pl}|2017r"][0]["horas"] for k in range(5)]), 0))
    cel.append(pct(-np.mean([(mfr(mk[f"beta=0.3|{mec}|{k}|C|2017r"]) - cheio).min() for k in range(5)])))
    lin.append(rot[mec] + " & " + " & ".join(cel) + r" \\")
full = [pct(mq(mk[f"beta={bb}|completo|2017r"])) for bb in [0.05, 0.3]]
hfull = f(mk["beta=0.3|completo|2017r"][0]["horas"], 0)
lin.append(r"\midrule" + "\n" + r"all locations kept & -- & \multicolumn{2}{c}{" + full[0]
           + r"} & \multicolumn{2}{c}{" + full[1] + r"} & \multicolumn{2}{c}{" + hfull + r"} & -- \\")
open(f"{OUT}/tab_mascara.tex", "w").write("\n".join(lin) + "\n")
put("nMascCompleto", full[1]); put("nMascCompletoCinco", full[0]); put("nMascCompletoH", hfull)
put("nMascSdMax", pct(max(sds), 1))
put("nMascPerdidasMax", pct(max(mk[k] for k in mk if k.startswith("perdidas")), 2))
put("nMascAlvo", pct(mk["alvo"], 1))
put("nMascCompletoBruto", pct(mq(mk["beta=0.3|completo|2017"])))
for mec, nm in [("aleatorio", "Alea"), ("regional", "Reg"), ("oeste", "Oeste")]:
    for pl in "DC":
        put(f"nMasc{nm}{pl}Bruto", pct(np.mean([mq(mk[f"beta=0.3|{mec}|{k}|{pl}|2017"]) for k in range(5)])))

# --- rodada 8: dimensionamento por meta de cobertura, suavizador sobre taxas, cruzamentos
r12 = J("rio_v2_r12")
r13 = J("rio_v2_r13")
lin, gq_meta, gh_meta, falta, sobra = [], [], [], [], []
for alvo_q, nm in [(0.80, "Oitenta"), (0.85, "OitentaCinco"), (0.90, "Noventa")]:
    eD, eC = r13[f"meta={alvo_q}|D"], r13[f"meta={alvo_q}|C"]
    qq = lambda e, k: e[k]["frac_ate_15min"]
    lin.append(" & ".join([f"{int(round(100 * alvo_q))}\\%", f(eD["horas"], 0), f(eC["horas"], 0),
                           pct(1 - eD["horas"] / eC["horas"]), f"{eD['pico']}", f"{eC['pico']}",
                           pct(qq(eD, "propria")), pct(qq(eC, "propria")), pct(qq(eD, "sob_C")),
                           pct(qq(eD, "sob_meio")), pct(qq(eC, "sob_meio"))]) + r" \\")
    put(f"nMeta{nm}HD", f(eD["horas"], 0)); put(f"nMeta{nm}HC", f(eC["horas"], 0))
    put(f"nMeta{nm}Def", pct(1 - eD["horas"] / eC["horas"]))
    put(f"nMeta{nm}QD", pct(qq(eD, "sob_C"))); put(f"nMeta{nm}QC", pct(qq(eC, "propria")))
    put(f"nMeta{nm}MeioD", pct(qq(eD, "sob_meio"))); put(f"nMeta{nm}MeioC", pct(qq(eC, "sob_meio")))
    gq_meta.append(r1(qq(eC, "propria")) - r1(qq(eD, "sob_C")))
    falta.append(round(100 * alvo_q, 1) - r1(qq(eD, "sob_C")))
    gh_meta.append(100 * (1 - eD["horas"] / eC["horas"]))
    sobra.append(100 * (eC["horas"] / eD["horas"] - 1))
open(f"{OUT}/tab_meta.tex", "w").write("\n".join(lin) + "\n")
put("nMetaFaltaMin", f"{min(falta):.1f}"); put("nMetaFaltaMax", f"{max(falta):.1f}")
put("nMetaSobraMin", f"{_arred(min(sobra), 0)}"); put("nMetaSobraMax", f"{_arred(max(sobra), 0)}")
put("nMetaDesvMax", pct(max(max(r13[k]["propria"]["dp"], r13[k]["sob_C"]["dp"]) for k in r13), 1))
put("nMetaErroMax", f"{max(abs(r13[f'meta={a}|C']['propria']['frac_ate_15min'] - a) for a in [0.8, 0.85, 0.9]) * 100:.1f}")
put("nMetaGapMin", f"{min(gq_meta):.1f}"); put("nMetaGapMax", f"{max(gq_meta):.1f}")
put("nMetaDefMin", f"{_arred(min(gh_meta), 0)}"); put("nMetaDefMax", f"{_arred(max(gh_meta), 0)}")
hd = r12["hetero_delta|D"], r12["hetero_delta|C"]
put("nHetDeltaD", pct(q(hd[0]))); put("nHetDeltaC", pct(q(hd[1])))
put("nFixaVinteD", pct(q(r12["frota_fixa_piso20|D"]))); put("nFixaVinteC", pct(q(r12["frota_fixa_piso20|C"])))
put("nTvCargaMed", pct(r12["tv_parcelas"]["media"], 1)); put("nTvCargaMax", pct(r12["tv_parcelas"]["max"], 1))
tx = r12["taxa"]
put("nTaxaNivel", pct(1 - tx["nivel_ajustado"] / tx["nivel_observado"]))
put("nTaxaDev", f(tx["desvio_teste"], 0))
put("nTaxaTrintaH", f(r12["taxa|beta=0.3"][0]["horas"], 0))
put("nTaxaTrintaQ", pct(np.mean([x["frac_ate_15min"] for x in r12["taxa|beta=0.3"]])))
put("nTaxaCincoH", f(r12["taxa|beta=0.05"][0]["horas"], 0))

# tempos medios simulados do despacho a chegada (comparacao com o relatorio da Fundacao Saude 2023)
_vg = J("rio_v2_viagem"); _pb = pr["por_base"]
_base = [_pb["D"]["resp_media_min"], _pb["C"]["resp_media_min"]] + [_vg[f"beta={b_}|base|{m_}"]["resp_media_min"] for b_ in ["0.2", "0.3"] for m_ in "DC"]
put("nRespMin", f"{_arred(min(_base), 0)}"); put("nRespMax", f"{_arred(max(_base), 0)}")
put("nRespVinteC", f(_vg["beta=0.3|vel20|C"]["resp_media_min"])); put("nRespVinteD", f(_vg["beta=0.3|vel20|D"]["resp_media_min"]))

import rio_v2_exp as X
_P = X.preparar()
put("nOwnTravel", f"{X.rede_de(_P).viagem_propria_media_h * 60:.1f}")
# decomposicao das horas que faltam ao plano D (por tipo de celula regiao-meia-hora)
_args = (_P["M1"], _P["M0"], _P["N"], _P["phat"], _P["pbar"], _P["pop"])
_lam = {m_: X.taxas(*_args, m_) for m_ in "DC"}
from rio_v2_fila import plano as _plano
for bb, nm in [(0.05, "Cinco"), (0.2, "Vinte"), (0.3, "Trinta")]:
    _d, _c = _plano(_lam["D"], 1.0, bb), _plano(_lam["C"], 1.0, bb)
    _perda = np.clip(_c - _d, 0, None)
    # so a segunda unidade de cada celula em que D fica com uma e C tem duas ou mais
    put(f"nSeg{nm}", pct(((_d == 1) & (_c >= 2)).sum() / _perda.sum(), 0))
# regiao que a reparticao proporcional sem piso deixa quase sem cobertura
_ev = _P["ev"]
_sem = np.bincount(_ev.r, minlength=_P["R"]) / (731 / 7)
_ir = int(np.argmin([min(r9b["proporcional|beta=0.3|C"]["frac_regiao"][i] for i in [i_]) for i_ in range(_P["R"])]))
put("nRegFracaSem", f"{_sem[_ir]:.0f}"); put("nRegFracaParc", pct(_sem[_ir] / _sem.sum(), 2))
# o arranjo do mascaramento de calibracao: semente das replicas do caso base


with open(f"{OUT}/numeros.tex", "w") as fh:
    fh.write("% Gerado por dados/tabelas_v2.py -- nao editar a mao\n")
    for k, v in mac.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"{len(mac)} macros")
for k, v in mac.items():
    print(k, v)
