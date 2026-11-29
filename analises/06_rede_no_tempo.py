"""A rede do dinheiro no tempo: a forma da rede muda perto da eleição?

Rede temporal em três fotografias: a camada dinheiro de cada ano é o conjunto de pares deputado × município com
pagamento naquele ano (valor_pago_<ano> > 0). Os pares são os do painel (base.py): 416 deputados, municípios da UF.

Por ano:
  1  tamanho da rede
  2  graus e hubs, contra a rede aleatória G(N, L) sorteada dentro de cada UF (mesmo método da análise 03)
  3  sobreposição com o voto forte 2022 (voto_forte.py), contra o curveball dentro de cada UF (mesmo acaso da 01)
  4  ligações novas (pares que recebem pela primeira vez na janela 2024-26) e a sobreposição delas com o voto forte
  5  do dinheiro ao voto: entre os pares que não eram voto forte em 2022, quantos viraram em 2026, pelo primeiro ano
     em que o par recebeu

Uso:  python3 analises/06_rede_no_tempo.py   (~3 min)
Saídas: resultados/06_rede_no_tempo.txt e resultados/figuras/06_rede_no_tempo.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from base import RESULTADOS, curveball, painel, salvar

# ---------------------------------------------------------------------------
# Parâmetros (todas as escolhas arbitrárias ficam aqui)
# ---------------------------------------------------------------------------
SEMENTE = 2026
ANOS = (2024, 2025, 2026)
N_SORTEIOS_GNL = 50        # redes G(N, L) por UF e por ano (graus), como na análise 03
N_SORTEIOS_CURVEBALL = 200 # redes do curveball por ano (sobreposição com o voto forte)
N_FAIXAS_Z = 10            # faixas (decis) do z 2022 para comparar pares com a mesma força prévia (item 5)

FIG = RESULTADOS / "figuras"
FIG.mkdir(parents=True, exist_ok=True)
AZUL, LARANJA, CINZA, TEXTO, TEXTO2, GRADE = "#257de0", "#f47230", "#9e9e9e", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXTO2, "axes.labelcolor": TEXTO, "xtick.color": TEXTO2,
    "ytick.color": TEXTO2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRADE, "grid.linewidth": 0.6, "legend.frameon": False, "figure.dpi": 150,
})
rng = np.random.default_rng(SEMENTE)


def br(x: float, casas: int = 1) -> str:
    """Número no formato brasileiro (1.234,5)."""
    return f"{x:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pct(x: float, casas: int = 1) -> str:
    return br(100 * x, casas) + "%"


# ---------------------------------------------------------------------------
# Dados
# ---------------------------------------------------------------------------
P = painel()
for a in ANOS:
    P[f"pago{a}"] = P[f"valor_pago_{a}"] > 0
P["primeiro_ano"] = np.select([P.pago2024, P.pago2025, P.pago2026], ["2024", "2025", "2026"], "nunca")
muns_uf = {uf: np.sort(g.cd_ibge.unique()) for uf, g in P.groupby("uf")}
fortes_dep = {d: set(g.cd_ibge[g.forte22]) for d, g in P.groupby("id_camara")}

# ligações de cada fotografia; "novas" = pares sem pagamento nos anos anteriores da janela
FOTO = {a: P[P[f"pago{a}"]] for a in ANOS}
NOVAS = {a: P[P[f"pago{a}"] & (P.primeiro_ano == str(a))] for a in ANOS if a > ANOS[0]}

txt = [
    "A REDE DO DINHEIRO NO TEMPO: 2024, 2025 E 2026",
    "",
    "Cada ano é uma fotografia da camada dinheiro: há ligação deputado–município quando houve pagamento naquele ano.",
    f"Pares do painel (base.py): {P.id_camara.nunique()} deputados, {P.uf.nunique()} UFs, {br(len(P), 0)} pares "
    "deputado × município da UF.",
    "Ressalvas: 2024 teve eleição municipal (outubro); 2026 vai só até setembro (pagamentos antes do 1º turno).",
    "",
]

# ---------------------------------------------------------------------------
# 1. Tamanho
# ---------------------------------------------------------------------------
um_ano = sum(P[f"pago{a}"].astype(int) for a in ANOS) == 1   # pares pagos num ano só: fração Pix exata naquele ano
tam = {}
for a in ANOS:
    e = FOTO[a]
    u = e[um_ano[e.index]]
    tam[a] = {
        "ligações": br(len(e), 0),
        "deputados": br(e.id_camara.nunique(), 0),
        "municípios": br(e.cd_ibge.nunique(), 0),
        "R$ pago (bi)": br(e[f"valor_pago_{a}"].sum() / 1e9, 2),
        "municípios por deputado (mediana)": br(e.groupby("id_camara").size().median(), 0),
        "Pix (pares pagos só neste ano)": f"{pct(u.valor_pix.sum() / u.valor.sum())} (n = {br(len(u), 0)})",
    }
tam = pd.DataFrame(tam)
u24, u26 = ((lambda u: u.valor_pix.sum() / u.valor.sum())(FOTO[a][um_ano[FOTO[a].index]]) for a in (2024, 2026))
pares_anos = sum(P[f"pago{a}"].astype(int) for a in ANOS)[P.recebeu]
txt += [
    "1. TAMANHO DA REDE EM CADA ANO",
    tam.to_string(),
    f"   pares com emenda na janela: {br(P.recebeu.sum(), 0)}; pagos em 1 ano: {pct((pares_anos == 1).mean())}, "
    f"em 2 anos: {pct((pares_anos == 2).mean())}, nos 3: {pct((pares_anos == 3).mean())}",
    "",
    "Leitura:",
    f"- 2024 é o ano menor (R$ {tam.loc['R$ pago (bi)', 2024]} bi). 2025 e 2026 têm quase o dobro de ligações. A maior",
    "  parte dos pares recebe num ano só: a rede muda bastante de um ano para o outro.",
    "- A base não separa o Pix por ano de pagamento; a fração Pix acima usa só os pares pagos num único ano, em que",
    f"  ela é exata. Nesses pares o Pix cai de {pct(u24, 0)} (2024) para {pct(u26, 0)} (2026), mas eles não representam todo o",
    "  dinheiro do ano (o Pix é pago de uma vez, e por isso aparece mais entre os pares de um ano só): é só um indício.",
    "",
]

# ---------------------------------------------------------------------------
# 2. Graus e hubs contra G(N, L)
# ---------------------------------------------------------------------------
def largura(e: pd.DataFrame) -> dict:
    """σ/⟨k⟩ do grau relativo (grau ÷ média do estado) e maior grau relativo, real e em G(N, L) por UF."""
    rd, rm, sd, sm = [], [], [], []
    for uf, g in e.groupby("uf"):
        deps = np.sort(g.id_camara.unique())
        muns = muns_uf[uf]
        kd = g.groupby("id_camara").size().reindex(deps).to_numpy()
        km = g.groupby("cd_ibge").size().reindex(muns, fill_value=0).to_numpy()
        nd, nm, L = len(deps), len(muns), len(g)
        rd.append(kd / (L / nd)); rm.append(km / (L / nm))
        for _ in range(N_SORTEIOS_GNL):
            idx = rng.choice(nd * nm, size=L, replace=False)
            sd.append(np.bincount(idx // nm, minlength=nd) / (L / nd))
            sm.append(np.bincount(idx % nm, minlength=nm) / (L / nm))
    rd, rm, sd, sm = (np.concatenate(x) for x in (rd, rm, sd, sm))
    return {"deputados: σ/⟨k⟩ real": rd.std(), "deputados: σ/⟨k⟩ acaso": sd.std(),
            "municípios: σ/⟨k⟩ real": rm.std(), "municípios: σ/⟨k⟩ acaso": sm.std(),
            "municípios: maior grau relativo real": rm.max(), "municípios: maior grau relativo acaso": sm.max()}


gr = pd.DataFrame({a: largura(FOTO[a]) for a in ANOS})
hub = {}
for a in ANOS:
    km = FOTO[a].groupby(["uf", "municipio"]).size()
    media_uf = FOTO[a].groupby("uf").size() / pd.Series({uf: len(m) for uf, m in muns_uf.items()})
    hub[a] = (km / media_uf.reindex(km.index.get_level_values("uf")).to_numpy()).idxmax()[1]
txt += [
    "2. GRAUS E HUBS, CONTRA A REDE ALEATÓRIA G(N, L) SORTEADA EM CADA UF",
    "   (grau relativo = grau ÷ grau médio do estado; σ/⟨k⟩ = desvio do grau relativo; G(N, L): mesmos deputados do ano,",
    f"   todos os municípios da UF, mesmo número de ligações; {N_SORTEIOS_GNL} sorteios por UF e ano)",
    gr.map(lambda x: br(x, 2)).to_string(),
    "",
    "Leitura:",
    f"- Em todos os anos os deputados são muito mais desiguais que no acaso (σ/⟨k⟩ de "
    f"{br(gr.loc['deputados: σ/⟨k⟩ real'].min(), 2)} a {br(gr.loc['deputados: σ/⟨k⟩ real'].max(), 2)},",
    f"  contra {br(gr.loc['deputados: σ/⟨k⟩ acaso'].max(), 2)} ou menos): uns espalham, outros concentram, todo ano.",
    f"- O maior hub é uma capital: {hub[2024]} em 2024 ({br(gr.loc['municípios: maior grau relativo real', 2024], 1)}× a "
    f"média do estado), {hub[2026]} em 2026 ({br(gr.loc['municípios: maior grau relativo real', 2026], 1)}×).",
    "  Fora o maior, a largura do lado dos municípios fica pouco acima do acaso em todos os anos: não há tendência",
    "  clara nos hubs de um ano para o outro.",
    "",
]

# ---------------------------------------------------------------------------
# 3 e 4. Sobreposição com o voto forte 2022, contra o curveball dentro de cada UF
# ---------------------------------------------------------------------------
def sobreposicao(e: pd.DataFrame) -> dict:
    """Ligações em voto forte 2022: observado e distribuição no curveball (mantém os graus dos dois lados, por UF)."""
    obs = int(e.forte22.sum())
    viz = {uf: g.groupby("id_camara").cd_ibge.apply(set) for uf, g in e.groupby("uf")}
    nulo = np.empty(N_SORTEIOS_CURVEBALL)
    for k in range(N_SORTEIOS_CURVEBALL):
        tot = 0
        for uf, v in viz.items():
            for dep, muns in zip(v.index, curveball(v.tolist(), rng)):
                tot += len(muns & fortes_dep[dep])
        nulo[k] = tot
    n = len(e)
    return {"n": n, "obs": obs / n, "acaso": nulo.mean() / n, "lo": np.percentile(nulo, 2.5) / n,
            "hi": np.percentile(nulo, 97.5) / n, "razão": obs / nulo.mean(), "z": (obs - nulo.mean()) / nulo.std()}


SOB = {a: sobreposicao(FOTO[a]) for a in ANOS}
SOBN = {a: sobreposicao(NOVAS[a]) for a in NOVAS}
rs_forte = {a: FOTO[a][f"valor_pago_{a}"][FOTO[a].forte22].sum() / FOTO[a][f"valor_pago_{a}"].sum() for a in ANOS}


def tab_sob(S: dict) -> pd.DataFrame:
    return pd.DataFrame({a: {"ligações": br(s["n"], 0), "em voto forte 2022": pct(s["obs"]),
                             "acaso (curveball)": f"{pct(s['acaso'])} [{pct(s['lo'])}–{pct(s['hi'])}]",
                             "razão": br(s["razão"], 2), "z": br(s["z"], 0)} for a, s in S.items()})


t3 = tab_sob(SOB)
t3.loc["R$ do ano em voto forte 2022"] = [pct(rs_forte[a]) for a in ANOS]
txt += [
    "3. O DINHEIRO DE CADA ANO CAI ONDE O DEPUTADO JÁ TINHA VOTO FORTE?",
    f"   (acaso = curveball dentro de cada UF, com os graus daquele ano; {N_SORTEIOS_CURVEBALL} sorteios; entre colchetes,",
    "   95% dos sorteios)",
    t3.to_string(),
    "",
    "Leitura:",
    f"- Todo ano o dinheiro cai em voto forte bem acima do acaso, mas a sobreposição cai ao longo do tempo: "
    f"{pct(SOB[2024]['obs'], 0)} das",
    f"  ligações em 2024, {pct(SOB[2025]['obs'], 0)} em 2025 e {pct(SOB[2026]['obs'], 0)} em 2026 "
    f"(razão sobre o acaso: {br(SOB[2024]['razão'], 2)}, {br(SOB[2025]['razão'], 2)} e {br(SOB[2026]['razão'], 2)}).",
    "- Em 2024, ano de eleição municipal, o dinheiro fica mais na base do deputado; perto da eleição dele, menos.",
    "",
    "4. LIGAÇÕES NOVAS: PARES QUE RECEBEM PELA PRIMEIRA VEZ NA JANELA 2024-26",
    "   (em 2024 não dá para separar as novas: o painel não tem os pagamentos de 2023; o acaso é o curveball só com as",
    "   ligações novas do ano, que mantém quantas cidades novas cada deputado ganhou e quantos financiadores novos",
    "   cada cidade ganhou)",
    tab_sob(SOBN).to_string(),
    "",
    "Leitura:",
    f"- As cidades que entram na rede de um deputado em 2025 e 2026 estão cada vez menos na base dele: "
    f"{pct(SOBN[2025]['obs'], 0)} das",
    f"  ligações novas de 2025 e {pct(SOBN[2026]['obs'], 0)} das de 2026 caem em voto forte 2022 "
    f"(razão sobre o acaso: {br(SOBN[2025]['razão'], 2)} e {br(SOBN[2026]['razão'], 2)}).",
    "- Perto da eleição, o deputado expande o dinheiro para território onde ainda não era forte.",
    "- O curveball das novas pode pôr uma ligação num par que já recebia antes; como esses pares são mais vezes voto",
    "  forte, o acaso fica um pouco mais alto, e a comparação é conservadora.",
    "",
]

# ---------------------------------------------------------------------------
# 5. Do dinheiro ao voto
# ---------------------------------------------------------------------------
Q = P[~P.forte22 & P.z22.notna()].copy()
Q["faixa_z"] = pd.qcut(Q.z22.rank(method="first"), N_FAIXAS_Z, labels=False)
peso = Q.faixa_z.value_counts(normalize=True).sort_index()
grupos = ["2024", "2025", "2026", "nunca"]
t5 = {}
for g in grupos:
    s = Q[Q.primeiro_ano == g]
    por_faixa = s.groupby("faixa_z").forte26.mean().reindex(peso.index)
    t5[g] = {"pares": br(len(s), 0), "viraram voto forte em 2026": pct(s.forte26.mean()),
             "mesma força em 2022 (padronizado)": pct((por_faixa * peso).sum()),
             "z 2022 mediano": br(s.z22.median(), 1)}
t5 = pd.DataFrame(t5)
taxa = {g: Q.forte26[Q.primeiro_ano == g].mean() for g in grupos}
padr = {g: (Q[Q.primeiro_ano == g].groupby("faixa_z").forte26.mean().reindex(peso.index) * peso).sum() for g in grupos}
txt += [
    "5. DO DINHEIRO AO VOTO: QUAIS LIGAÇÕES VIRARAM VOTO FORTE EM 2026, PELO PRIMEIRO ANO EM QUE O PAR RECEBEU",
    f"   (só pares que NÃO eram voto forte em 2022: {br(len(Q), 0)}; 'padronizado' = média das {N_FAIXAS_Z} faixas do z de",
    "   2022, com o mesmo peso para todos os grupos, para comparar pares com a mesma força prévia)",
    t5.to_string(),
    "",
    "Leitura:",
    f"- Onde o dinheiro chegou, o voto forte nasceu muito mais que onde não chegou ({pct(taxa['2024'], 0)}, "
    f"{pct(taxa['2025'], 0)} e {pct(taxa['2026'], 0)},",
    f"  contra {pct(taxa['nunca'], 0)} sem emenda). Com a mesma força em 2022: {pct(padr['2024'], 0)}, {pct(padr['2025'], 0)} e "
    f"{pct(padr['2026'], 0)}, contra {pct(padr['nunca'], 0)}.",
    "- Junto com o item 4: perto da eleição o deputado leva dinheiro para fora da base, e é nesses lugares que o voto",
    "  forte novo aparece (a predição de links da análise 05 mede isso com todas as pistas da rede).",
    "- É associação, não causa: o deputado pode mandar dinheiro para onde já esperava crescer.",
    "",
]

# ---------------------------------------------------------------------------
# Conclusões
# ---------------------------------------------------------------------------
txt += [
    "CONCLUSÕES",
    "",
    f"1. A rede do dinheiro muda de um ano para o outro: {pct((pares_anos == 1).mean(), 0)} dos pares recebem num ano só.",
    f"2. Em todos os anos os deputados são muito mais desiguais que no acaso (σ/⟨k⟩ ≈ "
    f"{br(gr.loc['deputados: σ/⟨k⟩ real'].mean(), 1)} contra ≈ {br(gr.loc['deputados: σ/⟨k⟩ acaso'].mean(), 1)});"
    " o maior hub é sempre uma capital.",
    f"3. O dinheiro sai da base perto da eleição: a fração das ligações em voto forte 2022 cai de {pct(SOB[2024]['obs'], 0)} (2024)"
    f" para {pct(SOB[2026]['obs'], 0)} (2026);",
    f"   entre as ligações novas, de {pct(SOBN[2025]['obs'], 0)} (2025) para {pct(SOBN[2026]['obs'], 0)} (2026). Continua acima do acaso.",
    f"4. Onde o dinheiro chegou, o voto forte de 2026 nasceu mais ({pct(min(padr[g] for g in grupos[:3]), 0)} a "
    f"{pct(max(padr[g] for g in grupos[:3]), 0)} com a mesma força em 2022, contra {pct(padr['nunca'], 0)}).",
    "5. Ressalvas: 2024 teve eleição municipal; 2026 vai só até setembro; é associação, não causa.",
    "",
    "Figura: resultados/figuras/06_rede_no_tempo.png",
]
salvar("\n".join(txt), "06_rede_no_tempo.txt")

# ---------------------------------------------------------------------------
# Figura
# ---------------------------------------------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})
x = np.array(ANOS)
for S, cor, rot, dx in [(SOB, AZUL, "todas as ligações do ano", -0.06), (SOBN, LARANJA, "ligações novas", 0.06)]:
    anos = np.array(sorted(S))
    obs = [100 * S[a]["obs"] for a in anos]
    lo = [100 * S[a]["lo"] for a in anos]
    hi = [100 * S[a]["hi"] for a in anos]
    ac = [100 * S[a]["acaso"] for a in anos]
    a1.vlines(anos + dx, lo, hi, color=CINZA, lw=6, alpha=0.5)
    a1.plot(anos + dx, ac, "_", color=TEXTO2, ms=10)
    a1.plot(anos + dx, obs, "o-", color=cor, lw=2, ms=7, label=rot)
    for a, o in zip(anos, obs):
        a1.annotate(f"{br(o, 0)}%", (a + dx, o), textcoords="offset points", xytext=(8, 2), fontsize=9, color=TEXTO)
a1.plot([], [], color=CINZA, lw=6, alpha=0.5, label="acaso (curveball, 95%)")
a1.set_xticks(x)
a1.set_ylim(0, max(100 * SOB[2024]["obs"], 60) + 10)
a1.set_ylabel("% das ligações em voto forte 2022")
a1.set_title("Ligações do ano que caem onde o deputado\njá tinha voto forte", loc="left", fontsize=10)
a1.legend(loc="lower left", fontsize=8.5)

rot = ["recebeu\nem 2024", "recebeu\nem 2025", "recebeu\nem 2026", "não\nrecebeu"]
xs = np.arange(len(grupos))
a2.set_axisbelow(True)
a2.bar(xs, [100 * padr[g] for g in grupos], color=[AZUL, AZUL, AZUL, CINZA], width=0.6)
for i, g in enumerate(grupos):
    a2.annotate(f"{br(100 * padr[g], 0)}%", (i, 100 * padr[g]), textcoords="offset points", xytext=(0, 3),
                ha="center", fontsize=9, color=TEXTO)
a2.set_xticks(xs, rot)
a2.set_ylabel("% que virou voto forte em 2026")
a2.set_title("Pares que não eram voto forte em 2022, pelo primeiro ano\nem que receberam (mesma força em 2022)",
             loc="left", fontsize=10)
fig.suptitle("Perto da eleição, o dinheiro sai da base; o voto forte novo aparece onde ele chega", x=0.01, ha="left",
             fontsize=12, color=TEXTO)
fig.tight_layout()
fig.savefig(FIG / "06_rede_no_tempo.png", bbox_inches="tight")
