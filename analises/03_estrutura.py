"""Propriedades da rede deputado–município (aulas 2, 3 e 4).

Mede, em cada camada: tamanho, densidade, graus, forças, hubs, componentes, distâncias e
intermediação. Para saber se um número é grande ou pequeno, compara com uma rede aleatória do mesmo
tamanho (modelo G(N, L) da aula 3) sorteada DENTRO DE CADA ESTADO: em cada UF, o mesmo número de
ligações entre os mesmos deputados e municípios, ao acaso. É dentro do estado porque 99,5% do
dinheiro e 100% dos votos ficam no estado do deputado.

Camadas:
  dinheiro         aresta = o deputado mandou emenda ao município (peso = R$)
  voto 2026        aresta = o deputado teve pelo menos 1 voto no município (peso = fatia da cidade)
  voto forte 2026  só as arestas de voto 2026 com mais votos do que o acaso daria (ver voto_forte.py)
  voto 2022        como voto 2026, na eleição anterior

Tamanho do município = votos válidos para deputado federal em 2022 (é o que existe para todos,
inclusive o AP). "R$ por eleitor" usa esse tamanho.

Uso:  python3 analises/03_estrutura.py     (~1 min)
Saídas: resultados/03_estrutura.txt, resultados/03_nos.csv e resultados/figuras/03_*.png
"""
import unicodedata

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from base import RESULTADOS, carregar, salvar
from voto_forte import classificar

N_SORTEIOS = 50          # redes aleatórias G(N, L) por estado
N_FONTES_DIST = 300      # nós de partida para estimar distâncias
N_FONTES_INTER = 1000    # nós de partida para estimar a intermediação
rng = np.random.default_rng(2026)
FIG = RESULTADOS / "figuras"
FIG.mkdir(parents=True, exist_ok=True)

CAPITAIS = {
    "AC": "Rio Branco", "AL": "Maceió", "AP": "Macapá", "AM": "Manaus", "BA": "Salvador", "CE": "Fortaleza",
    "DF": "Brasília", "ES": "Vitória", "GO": "Goiânia", "MA": "São Luís", "MT": "Cuiabá", "MS": "Campo Grande",
    "MG": "Belo Horizonte", "PA": "Belém", "PB": "João Pessoa", "PR": "Curitiba", "PE": "Recife", "PI": "Teresina",
    "RJ": "Rio de Janeiro", "RN": "Natal", "RS": "Porto Alegre", "RO": "Porto Velho", "RR": "Boa Vista",
    "SC": "Florianópolis", "SP": "São Paulo", "SE": "Aracaju", "TO": "Palmas",
}

# cores (texto em cinza-escuro; série observada em azul, acaso em laranja)
AZUL, LARANJA, TEXTO, TEXTO2, GRADE = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXTO2, "axes.labelcolor": TEXTO, "xtick.color": TEXTO2,
    "ytick.color": TEXTO2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRADE, "grid.linewidth": 0.6, "legend.frameon": False, "figure.dpi": 150,
})


def _sem_acento(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


# ---------------------------------------------------------------------------
# Dados
# ---------------------------------------------------------------------------
d = carregar()
dep, mun, din, v26, v22 = (d[k] for k in ("dep", "mun", "din", "v26", "v22"))
caps = {(uf, _sem_acento(n)) for uf, n in CAPITAIS.items()}
mun["capital"] = [(u, _sem_acento(n)) in caps for u, n in zip(mun.uf, mun.nome)]
assert mun.capital.sum() == 27, "capital não encontrada pelo nome"
mun["tamanho"] = mun.votos_validos_2022
M = mun.set_index("cd_ibge")
D = dep.set_index("id_camara")
D["partido"] = D.partidos_camara.str.split("/").str[-1]

forte = v26[classificar(v26, v26, mun, 2026).classe == "favorável"]


def padronizar(a: pd.DataFrame, peso: str, uf_dep: str, uf_mun: str) -> pd.DataFrame:
    return pd.DataFrame({"id_camara": a.id_camara, "cd_ibge": a.cd_ibge, "peso": a[peso],
                         "uf_dep": a[uf_dep], "uf_mun": a[uf_mun]}).reset_index(drop=True)


CAMADAS = {
    "dinheiro": padronizar(din, "valor", "uf_deputado", "uf_municipio"),
    "voto 2026": padronizar(v26, "fatia_cidade", "uf", "uf"),
    "voto forte 2026": padronizar(forte, "fatia_cidade", "uf", "uf"),
    "voto 2022": padronizar(v22, "fatia_cidade", "uf", "uf"),
}
mun_por_uf = mun.groupby("uf").size()


def grafo(a: pd.DataFrame) -> nx.Graph:
    """Rede bipartida: nós 'd<id>' (deputado) e 'm<ibge>' (município)."""
    G = nx.Graph()
    G.add_edges_from(zip("d" + a.id_camara, "m" + a.cd_ibge))
    return G


fmt = lambda x: f"{x:,.0f}".replace(",", ".")
pct = lambda x: f"{100 * x:.1f}%".replace(".", ",")
num = lambda x, c=2: f"{x:.{c}f}".replace(".", ",")
txt = []

# ---------------------------------------------------------------------------
# 1. Tamanho, densidade e componentes
# ---------------------------------------------------------------------------
linhas = []
for nome, a in CAMADAS.items():
    G = grafo(a)
    nd, nm, L = a.id_camara.nunique(), a.cd_ibge.nunique(), len(a)
    deps_uf = a.groupby("id_camara").uf_dep.first()
    pares_uf = deps_uf.map(mun_por_uf).sum()
    comps = sorted((len(c) for c in nx.connected_components(G)), reverse=True)
    linhas.append({
        "camada": nome, "deputados": nd, "municípios": nm, "arestas": L,
        "densidade": L / (nd * nm), "densidade na UF": (a.uf_dep == a.uf_mun).sum() / pares_uf,
        "<k> deputado": L / nd, "<k> município": L / nm,
        "componentes": len(comps), "maior componente": comps[0] / G.number_of_nodes(),
    })
tab1 = pd.DataFrame(linhas).set_index("camada")
t1 = tab1.copy()
for c in ["densidade", "densidade na UF", "maior componente"]:
    t1[c] = t1[c].map(pct)
for c in ["<k> deputado", "<k> município"]:
    t1[c] = t1[c].map(lambda x: num(x, 1))

a = CAMADAS["dinheiro"]
fora = a[a.uf_dep != a.uf_mun]
pontes = fora.groupby(["uf_dep", "uf_mun"]).agg(arestas=("peso", "size"), rs=("peso", "sum")).sort_values("rs", ascending=False)
G_din_uf = grafo(a[a.uf_dep == a.uf_mun])
comp_uf = nx.number_connected_components(G_din_uf)
G_din = grafo(a)
ufs_no_gigante = set(M.uf.reindex([n[1:] for n in max(nx.connected_components(G_din), key=len) if n[0] == "m"]))
f_rs = din[~din.mesma_uf & (din.uf_municipio == "RS")]
destinos_rs = ", ".join(f_rs.cd_ibge.map(M.nome).value_counts().head(6).index)

txt += [
    "PROPRIEDADES DA REDE — tamanho, densidade e componentes (aula 2)",
    "",
    t1.to_string(),
    "",
    "Leitura:",
    "- A densidade de toda a rede é baixa porque deputado quase só se liga a município do próprio estado. A",
    "  'densidade na UF' é a fração dos pares deputado × município do estado dele que têm ligação.",
    f"- Dinheiro: o deputado típico financia {pct(tab1.loc['dinheiro', 'densidade na UF'])} dos municípios do estado.",
    f"- Voto 2026: o deputado tem voto em {pct(tab1.loc['voto 2026', 'densidade na UF'])} dos municípios do estado. A camada é quase",
    "  completa, então o grau não diz nada; o que diferencia é o peso. Por isso a camada 'voto forte' existe.",
    f"- As camadas de voto têm um componente por estado ({tab1.loc['voto 2026', 'componentes']} em 2026, sem o AP): candidato só recebe voto no",
    "  próprio estado. Só o dinheiro liga um estado a outro.",
    f"- Dinheiro só com as ligações dentro da UF: {comp_uf} componentes (um por estado, exceto o DF, que não tem município",
    f"  além de Brasília). Com as {len(fora)} ligações para fora da UF ({pct(fora.peso.sum() / a.peso.sum())} do R$),",
    f"  {len(ufs_no_gigante)} estados viram um componente só ({pct(tab1.loc['dinheiro', 'maior componente'])} dos nós).",
    "",
    "Ligações de dinheiro para fora da UF do deputado (as 10 de maior valor, por par de estados):",
    pontes.head(10).assign(rs=lambda t: (t.rs / 1e6).round(1)).rename(columns={"rs": "R$ mi"}).to_string(),
    "Leitura: as pontes entre estados são de dois tipos.",
    f"- DF → GO ({pct(pontes.rs.get(('DF', 'GO'), 0) / fora.peso.sum())} do valor que sai da UF): o DF não tem prefeitura, então o dinheiro 'municipal'",
    "  dos deputados do DF vai para as cidades do entorno, em Goiás.",
    f"- Outros estados → RS: {len(f_rs)} ligações de {f_rs.id_camara.nunique()} deputados, {pct(f_rs.valor_pago_2024.sum() / f_rs.valor.sum())} pagos em 2024. Os destinos",
    f"  ({destinos_rs}) coincidem com as enchentes de maio de 2024.",
    "",
]

# ---------------------------------------------------------------------------
# 2. Graus contra a rede aleatória G(N, L) dentro de cada estado
# ---------------------------------------------------------------------------
def graus_obs_e_acaso(a: pd.DataFrame, n_sorteios: int):
    """Graus observados (só ligações dentro da UF) e graus de redes G(N, L) sorteadas por UF.

    Em cada UF: N = deputados da camada naquela UF + todos os municípios da UF; L = ligações observadas.
    Municípios sem nenhuma ligação entram com grau 0 nos dois casos.
    Também devolve o grau relativo (grau ÷ grau médio do estado), que tira o efeito do tamanho do estado:
    no RS há 497 municípios para financiar, em RR há 15.
    """
    a = a[a.uf_dep == a.uf_mun]
    od, om, sd, sm, rod, rom, rsd, rsm = ([] for _ in range(8))
    for uf, g in a.groupby("uf_dep"):
        deps = g.id_camara.unique()
        muns = mun.cd_ibge[mun.uf == uf].to_numpy()
        kd = g.groupby("id_camara").size().reindex(deps).to_numpy()
        km = g.groupby("cd_ibge").size().reindex(muns, fill_value=0).to_numpy()
        nd, nm, L = len(deps), len(muns), len(g)
        od.append(kd); om.append(km); rod.append(kd / (L / nd)); rom.append(km / (L / nm))
        for _ in range(n_sorteios):
            idx = rng.choice(nd * nm, size=L, replace=False)
            sd.append(np.bincount(idx // nm, minlength=nd))
            sm.append(np.bincount(idx % nm, minlength=nm))
            rsd.append(sd[-1] / (L / nd)); rsm.append(sm[-1] / (L / nm))
    return [np.concatenate(x) for x in (od, om, sd, sm, rod, rom, rsd, rsm)]


def resumo_graus(k: np.ndarray, rel: np.ndarray) -> dict:
    return {"média": k.mean(), "desvio": k.std(), "máximo": k.max(), "<k²>/<k>": (k ** 2).mean() / k.mean(),
            "grau 0": (k == 0).mean(), "desvio relativo": rel.std(), "máx. relativo": rel.max()}


tab2 = {}
graus = {}
for nome in ["dinheiro", "voto forte 2026"]:
    od, om, sd, sm, rod, rom, rsd, rsm = graus_obs_e_acaso(CAMADAS[nome], N_SORTEIOS)
    graus[nome] = (od, om, sd, sm)
    for lado, o, s, ro, rs_ in [("deputado", od, sd, rod, rsd), ("município", om, sm, rom, rsm)]:
        tab2[(nome, lado, "observado")] = resumo_graus(o, ro)
        tab2[(nome, lado, "acaso G(N,L)")] = resumo_graus(s, rs_)
tab2 = pd.DataFrame(tab2).T
tab2["máximo"] = tab2["máximo"].round(0)
t2 = tab2.copy()
t2["grau 0"] = t2["grau 0"].map(pct)
for c in ["média", "desvio", "<k²>/<k>", "desvio relativo", "máx. relativo"]:
    t2[c] = t2[c].map(lambda x: num(x, 1) if c in ("média", "desvio", "<k²>/<k>") else num(x, 2))
t2["máximo"] = t2["máximo"].map(fmt)

od, om, sd, sm = graus["dinheiro"]
fd, fm, _, _ = graus["voto forte 2026"]
txt += [
    "GRAUS — comparados com a rede aleatória G(N, L) sorteada em cada estado (aula 3)",
    f"(só ligações dentro da UF; municípios sem ligação entram com grau 0; {N_SORTEIOS} sorteios por estado)",
    "",
    t2.to_string(),
    "",
    "Leitura:",
    "- 'Relativo' = grau ÷ grau médio do estado. Ele tira o efeito do tamanho do estado, que também infla o desvio",
    "  da rede aleatória (no RS há 497 municípios para financiar, em RR há 15).",
    f"- Deputados, dinheiro: o desvio relativo é {num(tab2.loc[('dinheiro', 'deputado', 'observado'), 'desvio relativo'])} na rede real e {num(tab2.loc[('dinheiro', 'deputado', 'acaso G(N,L)'), 'desvio relativo'])} no acaso.",
    "  No acaso, todo deputado do estado teria quase o mesmo grau. Na rede real, uns espalham a emenda por centenas",
    "  de municípios e outros concentram em poucos: é uma escolha do deputado, não um efeito do tamanho.",
    f"- Municípios, dinheiro: o maior grau é {fmt(tab2.loc[('dinheiro', 'município', 'observado'), 'máximo'])} deputados, contra {fmt(tab2.loc[('dinheiro', 'município', 'acaso G(N,L)'), 'máximo'])} no acaso, e o maior grau relativo é",
    f"  {num(tab2.loc[('dinheiro', 'município', 'observado'), 'máx. relativo'], 1)}× a média do estado, contra {num(tab2.loc[('dinheiro', 'município', 'acaso G(N,L)'), 'máx. relativo'], 1)}× no acaso. Existem hubs: poucos municípios recebem de muitos",
    "  deputados. A rede aleatória não produz isso (a distribuição dela é estreita, quase uma Poisson).",
    f"- Voto forte, deputados: desvio relativo {num(tab2.loc[('voto forte 2026', 'deputado', 'observado'), 'desvio relativo'])} contra {num(tab2.loc[('voto forte 2026', 'deputado', 'acaso G(N,L)'), 'desvio relativo'])} no acaso. Há candidato de voto",
    "  espalhado (forte em centenas de municípios) e candidato de voto concentrado (forte em poucos).",
    f"- Voto forte, municípios: desvio relativo {num(tab2.loc[('voto forte 2026', 'município', 'observado'), 'desvio relativo'])} contra {num(tab2.loc[('voto forte 2026', 'município', 'acaso G(N,L)'), 'desvio relativo'])} no acaso. Aqui a rede real se parece",
    "  com a aleatória: não existe o município que é 'reduto de todo mundo'. O hub do dinheiro não tem equivalente no voto.",
    "- Mas a distribuição não é lei de potência: o grau do deputado tem teto (ele não tem como mandar emenda para",
    "  mais municípios do que o estado tem) e o do município também (não há mais deputados do que a bancada do estado).",
    "",
]

# figura: distribuição acumulada complementar (CCDF) dos graus, real × acaso
def ccdf(k: np.ndarray):
    k = np.sort(k[k > 0])
    return k, 1 - np.arange(len(k)) / len(k)


fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, o, s, titulo, unid in [
    (axs[0], od, sd, "Deputados: quantos municípios cada um financia", "municípios financiados (grau)"),
    (axs[1], om, sm, "Municípios: de quantos deputados cada um recebe", "deputados que mandaram emenda (grau)"),
]:
    x, y = ccdf(s)
    ax.plot(x, y, color=LARANJA, lw=2, label="rede aleatória G(N, L) por estado")
    x, y = ccdf(o)
    ax.plot(x, y, color=AZUL, lw=2, label="rede real")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(titulo, fontsize=10, color=TEXTO, loc="left")
    ax.set_xlabel(unid)
    ax.set_ylabel("fração com grau ≥ k")
axs[0].legend(loc="lower left")
fig.suptitle("Camada dinheiro: a rede real tem hubs que o acaso não produz", x=0.01, ha="left", fontsize=11, color=TEXTO)
fig.tight_layout()
fig.savefig(FIG / "03_graus_dinheiro.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# 3. Forças (peso somado) — aula 2, redes ponderadas
# ---------------------------------------------------------------------------
a = CAMADAS["dinheiro"]
nos_d = a.groupby("id_camara").agg(k=("peso", "size"), s=("peso", "sum"), maior=("peso", "max"))
nos_d["rs_por_municipio"] = nos_d.s / nos_d.k
nos_d["fatia_maior"] = nos_d.maior / nos_d.s
nos_m = a.groupby("cd_ibge").agg(k=("peso", "size"), s=("peso", "sum"))
nos_m = M[["nome", "uf", "tamanho", "capital"]].join(nos_m, how="left").fillna({"k": 0, "s": 0})
nos_m["rs_por_eleitor"] = nos_m.s / nos_m.tamanho.replace(0, np.nan)
cv = lambda x: x.std() / x.mean()
rec = nos_m[nos_m.k > 0]
beta = np.polyfit(np.log(rec.k), np.log(rec.s), 1)[0]
quint = pd.qcut(nos_m.tamanho, 5, labels=["20% menores", "2º", "3º", "4º", "20% maiores"])
por_tam = nos_m.groupby(quint, observed=True).agg(
    municipios=("k", "size"), deputados_medio=("k", "mean"), rs_mediano_mi=("s", lambda x: x.median() / 1e6),
    rs_por_eleitor_mediano=("rs_por_eleitor", "median"))
cap = nos_m[nos_m.capital & (nos_m.uf != "DF")]
txt += [
    "FORÇAS — o peso somado de cada nó (aula 2, redes ponderadas)",
    "",
    "Deputados (força = R$ que mandou a municípios):",
    f"  R$ por deputado: mediana R$ {num(nos_d.s.median() / 1e6, 1)} mi; variação relativa (desvio/média) = {num(cv(nos_d.s))}",
    f"  municípios por deputado: mediana {fmt(nos_d.k.median())}; variação relativa = {num(cv(nos_d.k))}",
    "  Leitura: a força varia pouco e o grau varia muito. O valor da emenda individual é o mesmo para todo deputado",
    "  (Constituição, art. 166); o que cada um escolhe é COMO dividir. Quem espalha manda pouco para cada",
    f"  município: correlação de Spearman entre grau e R$ médio por município = {num(nos_d.k.corr(nos_d.rs_por_municipio, method='spearman'))}.",
    "",
    "Municípios (força = R$ recebido):",
    f"  força cresce com o grau como s ~ k^{num(beta)} (ajuste log-log). Expoente abaixo de 1: o município que recebe de",
    "  muitos deputados recebe pouco de cada um (cada um manda uma 'parte' pequena para o hub).",
    f"  correlação de Spearman entre tamanho e R$ por eleitor = {num(nos_m.rs_por_eleitor.corr(nos_m.tamanho, method='spearman'))}",
    "",
    por_tam.round(1).to_string(),
    "",
    f"  As 26 capitais (sem o DF) têm {pct(cap.tamanho.sum() / nos_m.tamanho.sum())} dos eleitores e recebem {pct(cap.s.sum() / nos_m.s.sum())} do dinheiro.",
    "  Leitura: o município grande recebe de muitos deputados (é hub), mas recebe muito menos por eleitor. Em R$",
    "  absolutos a capital parece a mais beneficiada; por eleitor, é o município pequeno.",
    "",
]

fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
ax = axs[0]
ax.scatter(rec.k, rec.s / 1e6, s=8, color=AZUL, alpha=0.35, linewidths=0)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("deputados que mandaram emenda (grau)")
ax.set_ylabel("R$ recebido (milhões)")
ax.set_title("Quem recebe de mais deputados recebe mais", fontsize=10, color=TEXTO, loc="left")
ax = axs[1]
ok = nos_m.rs_por_eleitor > 0
ax.scatter(nos_m.tamanho[ok], nos_m.rs_por_eleitor[ok], s=8, color=AZUL, alpha=0.35, linewidths=0)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("tamanho do município (votos válidos, 2022)")
ax.set_ylabel("R$ por eleitor")
ax.set_title("…mas o município pequeno recebe mais por eleitor", fontsize=10, color=TEXTO, loc="left")
for nome_c, uf in [("São Paulo", "SP"), ("Rio De Janeiro", "RJ"), ("Belo Horizonte", "MG")]:
    r = nos_m[(nos_m.nome == nome_c) & (nos_m.uf == uf)].iloc[0]
    ax.annotate(nome_c.replace(" De ", " de "), (r.tamanho, r.rs_por_eleitor), xytext=(-8, 8),
                textcoords="offset points", ha="right", fontsize=8, color=TEXTO2)
fig.suptitle("Camada dinheiro: força dos municípios", x=0.01, ha="left", fontsize=11, color=TEXTO)
fig.tight_layout()
fig.savefig(FIG / "03_forca_municipios.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 3.8))
ax.scatter(nos_d.k, nos_d.s / 1e6, s=10, color=AZUL, alpha=0.5, linewidths=0)
ax.set_xscale("log")
ax.set_xlabel("municípios financiados (grau)")
ax.set_ylabel("R$ mandados a municípios (milhões)")
ax.set_title("Deputados: o número de municípios varia muito mais que o valor", fontsize=10, color=TEXTO, loc="left")
fig.tight_layout()
fig.savefig(FIG / "03_deputados_grau_forca.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# 4. Hubs
# ---------------------------------------------------------------------------
def com_nome_dep(t: pd.DataFrame) -> pd.DataFrame:
    return D[["nome", "uf", "partido"]].join(t, how="right")


titulares = nos_d[nos_d.s >= 50e6]  # mandato (quase) completo: tira suplentes de passagem
esp = com_nome_dep(nos_d.sort_values("k", ascending=False).head(10))
conc = com_nome_dep(titulares.sort_values("k").head(10))
show_d = lambda t: t.assign(s=(t.s / 1e6).round(1), rs_por_municipio=(t.rs_por_municipio / 1e6).round(2),
                            fatia_maior=t.fatia_maior.map(pct))[["nome", "uf", "partido", "k", "s", "rs_por_municipio", "fatia_maior"]] \
    .rename(columns={"k": "municípios", "s": "R$ mi", "rs_por_municipio": "R$ mi/mun", "fatia_maior": "% no maior"})
show_m = lambda t: t.assign(s=(t.s / 1e6).round(1), rs_por_eleitor=t.rs_por_eleitor.round(0), k=t.k.astype(int),
                            tamanho=t.tamanho.map(fmt))[["nome", "uf", "k", "s", "tamanho", "rs_por_eleitor"]] \
    .rename(columns={"k": "deputados", "s": "R$ mi", "tamanho": "eleitores*", "rs_por_eleitor": "R$/eleitor"})
top27 = nos_m.sort_values("k", ascending=False).head(27)
dentro = a[a.uf_dep == a.uf_mun]
bancada = dentro.groupby("uf_dep").id_camara.nunique()
k_dentro = dentro.groupby("cd_ibge").size()
frac_cap = nos_m[nos_m.capital & (nos_m.uf != "DF")].assign(
    frac=lambda t: k_dentro.reindex(t.index).fillna(0) / t.uf.map(bancada)).sort_values("frac", ascending=False)

fk = forte.groupby("id_camara").size().rename("redutos")
fm_ = forte.groupby("cd_ibge").size().rename("deputados_fortes")
top_fortes = M[["nome", "uf", "tamanho"]].join(fm_, how="right").sort_values("deputados_fortes", ascending=False).head(10)
mais_redutos = D[["nome", "uf", "partido"]].join(fk, how="right").sort_values("redutos", ascending=False).head(10)
txt += [
    "HUBS",
    "",
    "Deputados que mais espalham a emenda (maior grau):",
    show_d(esp).to_string(),
    "",
    "Deputados que mais concentram (menor grau, entre os que mandaram pelo menos R$ 50 mi):",
    show_d(conc).to_string(),
    "",
    "Municípios que recebem de mais deputados (maior grau):",
    show_m(nos_m.sort_values("k", ascending=False).head(10)).to_string(),
    f"  {top27.capital.sum()} dos 27 municípios de maior grau são capitais. O grau depende do tamanho da bancada (SP tem 70",
    "  cadeiras, RR tem 8); em fração dos deputados do estado que mandaram emenda para ela, a capital fica assim:",
    "  " + ", ".join(f"{r.nome} {pct(r.frac)}" for r in frac_cap.itertuples()),
    "",
    "Municípios que mais recebem em R$:",
    show_m(nos_m.sort_values("s", ascending=False).head(10)).to_string(),
    "",
    "Municípios que mais recebem por eleitor:",
    show_m(nos_m.sort_values("rs_por_eleitor", ascending=False).head(10)).to_string(),
    "  * eleitores = votos válidos para deputado federal em 2022",
    "",
    "Camada voto forte 2026 — municípios onde mais deputados têm voto forte (os mais disputados):",
    top_fortes.assign(tamanho=top_fortes.tamanho.map(fmt)).rename(columns={"tamanho": "eleitores*"}).to_string(),
    "",
    "Camada voto forte 2026 — deputados com mais municípios de voto forte:",
    mais_redutos.to_string(),
    "",
]

# ---------------------------------------------------------------------------
# 4b. Espalhar ou concentrar rende mais voto? (grau do deputado × resultado)
# ---------------------------------------------------------------------------
from scipy.stats import spearmanr

ok = ((D.cargo_2022 == "DEPUTADO FEDERAL") & (D.cargo_2026 == "DEPUTADO FEDERAL")
      & (D.uf_tse_2022 == D.uf_tse_2026) & ~D.uf_tse_2026.isin(["AP", "DF"]))
den = a[a.uf_dep == a.uf_mun]
e = den.groupby("id_camara").agg(k=("peso", "size"), s=("peso", "sum")).join(D[["uf", "resultado_2026"]])
e = e[e.index.isin(D.index[ok]) & (e.s >= 30e6)]
e["k_rel"] = e.k / e.groupby("uf").k.transform("mean")
e["crescimento"] = v26.groupby("id_camara").votos.sum().reindex(e.index) / v22.groupby("id_camara").votos.sum().reindex(e.index) - 1
e = e.dropna(subset=["crescimento"])
e["eleito"] = e.resultado_2026.str.startswith("ELEITO")
e["estratégia"] = pd.qcut(e.k_rel, 3, labels=["concentra", "meio", "espalha"])
rho, p_rho = spearmanr(e.k_rel, e.crescimento)
estr = e.groupby("estratégia", observed=True).agg(
    deputados=("k", "size"), municipios_mediano=("k", "median"),
    crescimento_mediano=("crescimento", "median"), eleitos=("eleito", "mean"))
txt += [
    "ESPALHAR OU CONCENTRAR RENDE MAIS VOTO? (deputados que disputaram 2022 e 2026 pelo mesmo estado, sem AP e DF,",
    f"com pelo menos R$ 30 mi em emendas municipais: {len(e)} deputados)",
    "  estratégia = terço do grau relativo (municípios financiados ÷ média do estado)",
    estr.assign(crescimento_mediano=estr.crescimento_mediano.map(pct), eleitos=estr.eleitos.map(pct)).to_string(),
    f"  correlação de Spearman entre grau relativo e crescimento do voto: {num(rho)} (p = {num(p_rho)})",
    "  Leitura: não há diferença clara. Espalhar ou concentrar a emenda não se associa a crescer mais no total de votos",
    "  nem a se reeleger mais. (Isso é o total do deputado no estado; onde o dinheiro chega, ver analises/02.)",
    "",
]

# ---------------------------------------------------------------------------
# 5. Distâncias e intermediação (aulas 2, 3 e 4) na camada dinheiro
# ---------------------------------------------------------------------------
gig = G_din.subgraph(max(nx.connected_components(G_din), key=len)).copy()
nos = list(gig.nodes)
fontes = rng.choice(len(nos), size=min(N_FONTES_DIST, len(nos)), replace=False)
dists = []
for i in fontes:
    dd = nx.single_source_shortest_path_length(gig, nos[i])
    dists.extend(v for v in dd.values() if v > 0)
dists = np.array(dists)
N, L = gig.number_of_nodes(), gig.number_of_edges()
k_med = 2 * L / N
d_acaso = np.log(N) / np.log(k_med)

sp = a[(a.uf_dep == "SP") & (a.uf_mun == "SP")]
G_sp = grafo(sp)
d_sp = []
nos_sp = list(G_sp.nodes)
for i in rng.choice(len(nos_sp), size=min(N_FONTES_DIST, len(nos_sp)), replace=False):
    d_sp.extend(v for v in nx.single_source_shortest_path_length(G_sp, nos_sp[i]).values() if v > 0)
d_sp = np.array(d_sp)

inter = nx.betweenness_centrality(gig, k=min(N_FONTES_INTER, N), seed=2026)
top_inter = sorted(inter.items(), key=lambda x: -x[1])[:12]


def rotulo(no: str) -> str:
    if no[0] == "d":
        r = D.loc[no[1:]]
        return f"deputado  {r.nome} ({r.uf}, {r.partido})"
    r = M.loc[no[1:]]
    return f"município {r.nome} ({r.uf})"


txt += [
    "DISTÂNCIAS (aulas 2 e 3) — camada dinheiro, maior componente",
    f"  {fmt(N)} nós, {fmt(L)} arestas, grau médio {num(k_med, 1)}",
    f"  distância média <d> = {num(dists.mean())} passos; maior distância encontrada = {dists.max()} "
    f"(estimado a partir de {len(fontes)} nós)",
    f"  rede aleatória do mesmo tamanho: <d> ≈ ln N / ln <k> = {num(d_acaso)}",
    f"  só SP: <d> = {num(d_sp.mean())}; maior = {d_sp.max()}",
    "  Leitura: dentro do estado é um 'mundo pequeno' (deputado → município → deputado: dois deputados quase sempre",
    "  têm um município financiado em comum). Entre estados a distância cresce, porque a ponte é estreita: poucas",
    "  ligações cruzam a fronteira.",
    "",
    "INTERMEDIAÇÃO (aula 4) — quem está no caminho entre os estados (camada dinheiro, maior componente)",
    *[f"  {num(v, 3)}  {rotulo(n)}" for n, v in top_inter],
    "  Leitura: os nós com maior intermediação são as pontes entre estados: deputados que mandam emenda para",
    "  fora da própria UF e os municípios que recebem deles.",
    "",
]

# ---------------------------------------------------------------------------
# Saídas
# ---------------------------------------------------------------------------
tab_nos = pd.concat([
    D[["nome", "uf", "partido"]].join(nos_d[["k", "s"]], how="right").join(fk).assign(tipo="deputado"),
    M[["nome", "uf", "tamanho", "capital"]].join(nos_m[["k", "s", "rs_por_eleitor"]]).join(fm_).assign(tipo="município"),
])
tab_nos["intermediacao"] = [inter.get(("d" if t == "deputado" else "m") + i, np.nan) for i, t in zip(tab_nos.index, tab_nos.tipo)]
tab_nos = tab_nos.rename(columns={"k": "grau_dinheiro", "s": "rs_dinheiro", "redutos": "grau_voto_forte",
                                  "deputados_fortes": "grau_voto_forte_mun"})
tab_nos["grau_voto_forte"] = tab_nos.grau_voto_forte.fillna(tab_nos.grau_voto_forte_mun)
tab_nos = tab_nos.drop(columns="grau_voto_forte_mun")
tab_nos.index.name = "id"
tab_nos.round(6).to_csv(RESULTADOS / "03_nos.csv")
txt.append("Figuras: resultados/figuras/03_graus_dinheiro.png, 03_forca_municipios.png, 03_deputados_grau_forca.png")
salvar("\n".join(txt), "03_estrutura.txt")
