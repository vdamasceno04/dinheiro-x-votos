"""Colegas de partido e de chapa andam juntos na rede? (aulas 2, 3 e 5)

Projeção deputado–deputado (aula 2), feita dentro de cada estado:
  dinheiro    peso = número de municípios que os dois deputados financiam
  voto forte  peso = número de municípios em que os dois têm voto forte (ver voto_forte.py)

Pergunta: o peso dessas ligações fica mais entre colegas do mesmo partido (ou da mesma chapa) do que
o acaso daria?
  - fração do peso que fica entre colegas;
  - modularidade da divisão por partido (aula 5): Q > 0 quando há mais peso dentro dos grupos do que
    o esperado pelos graus.
Acaso (aula 3): sorteamos de novo os partidos entre os deputados do mesmo estado, mantendo quantos
deputados cada partido tem ali (N_SORTEIOS vezes). Se o observado fica acima de quase todos os
sorteios, colegas se juntam mais do que o acaso; se fica abaixo, se evitam.

Comunidades (aula 5): Louvain na projeção de cada estado. Comparamos as comunidades com os partidos
(pureza: fração dos deputados que são do partido mais comum da comunidade) e com a geografia
(distância entre as bases eleitorais: o centro geográfico dos votos de 2022 de cada deputado).

Grupos:
  partido      último partido do deputado na Câmara (o de hoje; é o da candidatura de 2026 em 97% dos casos)
  chapa        federação do partido em 2026, ou o próprio partido se ele não está em federação
  partido 2022 partido na eleição de 2022 (teste de robustez: a maior parte da emenda foi escrita antes da
               janela de troca de partido de 2026)
Fica fora o DF: um município só, não dá para projetar.

Uso:  python3 analises/04_partidos.py     (~2 min)
Saídas: resultados/04_partidos.txt, resultados/04_por_uf.csv e resultados/figuras/04_*.png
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

N_SORTEIOS = 2000
SEMENTE = 2026
FIG = RESULTADOS / "figuras"
FIG.mkdir(parents=True, exist_ok=True)

AZUL, LARANJA, VERDE_AGUA, CINZA, TEXTO, TEXTO2, GRADE = (
    "#257de0", "#f47230", "#00b894", "#bdbdbd", "#191919", "#666666", "#e6e6e6")
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXTO2, "axes.labelcolor": TEXTO, "xtick.color": TEXTO2,
    "ytick.color": TEXTO2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRADE, "grid.linewidth": 0.6, "legend.frameon": False, "figure.dpi": 150,
})


# ---------------------------------------------------------------------------
# Partidos, chapas e bases eleitorais
# ---------------------------------------------------------------------------
def norm_partido(p) -> str | float:
    """Mesma grafia para o mesmo partido nas três fontes (Câmara, TSE 2022, TSE 2026)."""
    if not isinstance(p, str) or p in ("S.PART.", ""):
        return np.nan
    p = unicodedata.normalize("NFKD", p).encode("ascii", "ignore").decode().upper().replace(" ", "")
    return {"PCDOB": "PCdoB", "PODEMOS": "PODE", "UNIAO": "UNIÃO"}.get(p, p)


def partido_atual(partidos_camara) -> str | float:
    """Último partido na Câmara, pulando 'sem partido'."""
    if not isinstance(partidos_camara, str):
        return np.nan
    ps = [norm_partido(p) for p in partidos_camara.split("/")]
    ps = [p for p in ps if isinstance(p, str)]
    return ps[-1] if ps else np.nan


def federacoes(col: pd.Series) -> dict:
    """partido -> nome da federação, a partir de valores como '13-PT/65-PC do B/43-PV' ou 'PT/PC do B/PV'."""
    fed = {}
    for v in col.dropna().unique():
        membros = [norm_partido(x.split("-", 1)[-1]) for x in v.split("/")]
        nome = "/".join(membros)
        for m in membros:
            fed[m] = nome
    return fed


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


d = carregar()
dep, mun, din, v26, v22 = (d[k] for k in ("dep", "mun", "din", "v26", "v22"))
M = mun.set_index("cd_ibge")
D = dep.set_index("id_camara").copy()
fed26, fed22 = federacoes(D.federacao_2026), federacoes(D.federacao_2022)
D["partido"] = D.partidos_camara.map(partido_atual)
D["chapa"] = D.partido.map(lambda p: fed26.get(p, p) if isinstance(p, str) else np.nan)
D["partido_2022n"] = D.partido_2022.map(norm_partido)
D["chapa_2022"] = D.partido_2022n.map(lambda p: fed22.get(p, p) if isinstance(p, str) else np.nan)
D["partido_2026n"] = D.partido_2026.map(norm_partido)
D["chapa_2026"] = D.partido_2026n.map(lambda p: fed26.get(p, p) if isinstance(p, str) else np.nan)

# base eleitoral: centro geográfico dos votos de 2022 (sem voto em 2022: centro do dinheiro)
def centro(arestas: pd.DataFrame, peso: str) -> pd.DataFrame:
    a = arestas.join(M[["latitude", "longitude"]], on="cd_ibge")
    w = a[peso]
    return pd.DataFrame({"lat": (a.latitude * w).groupby(a.id_camara).sum() / w.groupby(a.id_camara).sum(),
                         "lon": (a.longitude * w).groupby(a.id_camara).sum() / w.groupby(a.id_camara).sum()})


base = centro(v22, "votos").combine_first(centro(din, "valor"))

forte = {ano: v[classificar(v, v, mun, ano).classe == "favorável"] for ano, v in ((2026, v26), (2022, v22))}


# ---------------------------------------------------------------------------
# Projeção e testes
# ---------------------------------------------------------------------------
def projecoes(arestas: pd.DataFrame, uf_dep: pd.Series) -> dict:
    """Por UF: (ids dos deputados, matriz W de municípios em comum, matriz B deputado × município)."""
    a = arestas[arestas.id_camara.map(uf_dep) == arestas.cd_ibge.map(M.uf)]
    out = {}
    for uf, g in a.groupby(a.id_camara.map(uf_dep)):
        if uf == "DF":
            continue
        ids = np.array(sorted(g.id_camara.unique()))
        muns = np.array(sorted(g.cd_ibge.unique()))
        B = np.zeros((len(ids), len(muns)))
        B[np.searchsorted(ids, g.id_camara), np.searchsorted(muns, g.cd_ibge)] = 1
        W = B @ B.T
        np.fill_diagonal(W, 0)
        out[uf] = (ids, W, B)
    return out


def um_quente(rotulos: np.ndarray) -> np.ndarray:
    _, inv = np.unique(rotulos, return_inverse=True)
    G = np.zeros((len(rotulos), inv.max() + 1))
    G[np.arange(len(rotulos)), inv] = 1
    return G


def dentro(W: np.ndarray, G: np.ndarray) -> float:
    """Peso total das ligações entre deputados do mesmo grupo (cada par uma vez)."""
    return np.einsum("ig,ij,jg->", G, W, G) / 2


def modularidade(W: np.ndarray, G: np.ndarray) -> float:
    k = W.sum(1)
    m2 = k.sum()
    if m2 == 0:
        return np.nan
    return (np.einsum("ig,ij,jg->", G, W, G) - ((G.T @ k) ** 2).sum() / m2) / m2


def testar(proj: dict, grupo: pd.Series, rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray, float]:
    """Fração do peso entre colegas e modularidade, observadas e no acaso (partidos sorteados no estado).

    Deputados sem grupo (sem partido conhecido) ficam fora do teste naquele estado.
    Devolve a tabela por UF, a distribuição nula da fração nacional e a fração nacional observada.
    """
    linhas, nulo_nac, obs_nac, tot_nac = [], np.zeros(N_SORTEIOS), 0.0, 0.0
    for uf, (ids, W, _) in proj.items():
        rot = grupo.reindex(ids).to_numpy()
        ok = pd.notna(rot)
        if ok.sum() < 3:
            continue
        Wk, rk = W[np.ix_(ok, ok)], rot[ok].astype(str)
        tot = Wk.sum() / 2
        if tot == 0:
            continue
        G = um_quente(rk)
        obs = dentro(Wk, G)
        nulo = np.array([dentro(Wk, G[rng.permutation(len(rk))]) for _ in range(N_SORTEIOS)])
        q_nulo = [modularidade(Wk, G[rng.permutation(len(rk))]) for _ in range(200)]
        linhas.append({
            "uf": uf, "deputados": len(rk), "grupos": G.shape[1],
            "fração obs": obs / tot, "fração acaso": nulo.mean() / tot,
            "razão": obs / nulo.mean() if nulo.mean() > 0 else np.nan,
            "acaso 2,5%": np.percentile(nulo, 2.5) / nulo.mean() if nulo.mean() > 0 else np.nan,
            "acaso 97,5%": np.percentile(nulo, 97.5) / nulo.mean() if nulo.mean() > 0 else np.nan,
            "p acima": (nulo >= obs).mean(), "p abaixo": (nulo <= obs).mean(),
            "Q obs": modularidade(Wk, G), "Q acaso": np.mean(q_nulo),
        })
        nulo_nac += nulo
        obs_nac += obs
        tot_nac += tot
    return pd.DataFrame(linhas).set_index("uf"), nulo_nac / tot_nac, obs_nac / tot_nac


def linha_nacional(nome: str, obs: float, nulo: np.ndarray) -> str:
    z = (obs - nulo.mean()) / nulo.std()
    lado = "acima" if obs > nulo.mean() else "abaixo"
    p = (nulo >= obs).mean() if lado == "acima" else (nulo <= obs).mean()
    p_txt = f"< {1 / N_SORTEIOS:.4f}".replace(".", ",") if p == 0 else f"= {p:.4f}".replace(".", ",")
    return (f"  {nome:<34} observado {100 * obs:5.1f}%   acaso {100 * nulo.mean():5.1f}%   "
            f"razão {obs / nulo.mean():.2f}   z = {z:+.1f}   ({lado} do acaso; p {p_txt})").replace(".", ",")


rng = np.random.default_rng(SEMENTE)
uf_camara = D.uf
uf_2026 = D.uf_tse_2026.where(D.cargo_2026 == "DEPUTADO FEDERAL")
uf_2022 = D.uf_tse_2022.where(D.cargo_2022 == "DEPUTADO FEDERAL")
P = {
    "dinheiro": projecoes(din, uf_camara),
    "voto forte 2026": projecoes(forte[2026], uf_2026),
    "voto forte 2022": projecoes(forte[2022], uf_2022),
}
testes = {
    ("dinheiro", "partido"): ("dinheiro", D.partido),
    ("dinheiro", "chapa (federação)"): ("dinheiro", D.chapa),
    ("dinheiro", "partido 2022"): ("dinheiro", D.partido_2022n),
    ("voto forte 2026", "partido 2026"): ("voto forte 2026", D.partido_2026n),
    ("voto forte 2026", "chapa 2026"): ("voto forte 2026", D.chapa_2026),
    ("voto forte 2022", "partido 2022"): ("voto forte 2022", D.partido_2022n),
    ("voto forte 2022", "chapa 2022"): ("voto forte 2022", D.chapa_2022),
}
R = {}
for chave, (camada, grupo) in testes.items():
    R[chave] = testar(P[camada], grupo, rng)

fmt = lambda x: f"{x:,.0f}".replace(",", ".")
pct = lambda x: f"{100 * x:.1f}%".replace(".", ",")
num = lambda x, c=2: f"{x:.{c}f}".replace(".", ",")

txt = [
    "COLEGAS DE PARTIDO E DE CHAPA ANDAM JUNTOS NA REDE?",
    "",
    "Projeção deputado–deputado dentro de cada estado (sem o DF):",
    "  dinheiro         peso = municípios que os dois financiam",
    "  voto forte       peso = municípios em que os dois têm voto forte",
    f"Acaso: partidos sorteados de novo entre os deputados do mesmo estado ({fmt(N_SORTEIOS)} sorteios por estado).",
    "",
    "1. Fração do peso da projeção que fica entre colegas (todos os estados juntos)",
    *[linha_nacional(f"{camada} / {grupo}", R[(camada, grupo)][2], R[(camada, grupo)][1]) for camada, grupo in testes],
    "  (razão = observado ÷ média dos sorteios; z = quantos desvios dos sorteios o observado fica do acaso)",
    "",
]

# por UF (dinheiro / partido e voto forte 2026 / chapa 2026)
def tab_uf(chave) -> pd.DataFrame:
    t = R[chave][0].copy()
    sig = np.where(t["p acima"] < 0.05, "acima", np.where(t["p abaixo"] < 0.05, "abaixo", ""))
    t = t.assign(**{"fração obs": t["fração obs"].map(pct), "fração acaso": t["fração acaso"].map(pct),
                    "razão": t["razão"].map(num), "Q obs": t["Q obs"].map(lambda x: num(x, 3)),
                    "Q acaso": t["Q acaso"].map(lambda x: num(x, 3)), "vs acaso": sig})
    return t[["deputados", "grupos", "fração obs", "fração acaso", "razão", "Q obs", "Q acaso", "vs acaso"]] \
        .sort_values("deputados", ascending=False)


t_din, t_voto = tab_uf(("dinheiro", "partido")), tab_uf(("voto forte 2026", "chapa 2026"))
txt += [
    "Nas tabelas por estado, Q é a modularidade da divisão por partido (aula 5). Ela fica negativa até nos sorteios",
    "porque a projeção não tem auto-laço e os grupos são pequenos: o termo esperado k_i·k_j/2m conta o próprio",
    "deputado. Por isso a comparação justa é Q obs contra Q acaso, e não contra zero.",
    "",
    "2. Por estado — dinheiro, partido",
    t_din.to_string(),
    f"   estados acima do acaso (p < 0,05): {(t_din['vs acaso'] == 'acima').sum()} de {len(t_din)}; "
    f"abaixo: {(t_din['vs acaso'] == 'abaixo').sum()}",
    "",
    "3. Por estado — voto forte 2026, chapa 2026",
    t_voto.to_string(),
    f"   estados acima do acaso (p < 0,05): {(t_voto['vs acaso'] == 'acima').sum()} de {len(t_voto)}; "
    f"abaixo: {(t_voto['vs acaso'] == 'abaixo').sum()}",
    "",
]

# ---------------------------------------------------------------------------
# 4. Pares: mesmo partido, mesma federação (outro partido), chapas diferentes — com controle de território
# ---------------------------------------------------------------------------
def pares_dinheiro() -> pd.DataFrame:
    """Um par por dupla de deputados do mesmo estado (camada dinheiro)."""
    fc = v22.pivot_table(index="id_camara", columns="cd_ibge", values="fatia_candidato", fill_value=0)
    linhas = []
    for uf, (ids, W, B) in P["dinheiro"].items():
        k = B.sum(1)
        F = fc.reindex(ids).reindex(columns=M.index[M.uf == uf], fill_value=0).fillna(0).to_numpy()
        tem22 = pd.Index(ids).isin(fc.index)
        i, j = np.triu_indices(len(ids), 1)
        comum = W[i, j]
        jac = comum / (k[i] + k[j] - comum)
        terr = np.minimum(F[i], F[j]).sum(1)
        dist = haversine(base.lat.reindex(ids).to_numpy()[i], base.lon.reindex(ids).to_numpy()[i],
                         base.lat.reindex(ids).to_numpy()[j], base.lon.reindex(ids).to_numpy()[j])
        linhas.append(pd.DataFrame({"uf": uf, "a": ids[i], "b": ids[j], "comum": comum, "jaccard": jac,
                                    "territorio": np.where(tem22[i] & tem22[j], terr, np.nan), "dist_km": dist}))
    pr = pd.concat(linhas, ignore_index=True)
    pa, pb = pr.a.map(D.partido), pr.b.map(D.partido)
    ca, cb = pr.a.map(D.chapa), pr.b.map(D.chapa)
    pr["classe"] = np.select([pa.isna() | pb.isna(), pa == pb, ca == cb],
                             [None, "mesmo partido", "mesma federação"], "chapas diferentes")
    return pr[pr.classe.notna()]


pr = pares_dinheiro()
pr["faixa_terr"] = pr.groupby("uf").territorio.transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
pr["faixa_dist"] = pr.groupby("uf").dist_km.transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
classes = ["mesmo partido", "mesma federação", "chapas diferentes"]
resumo_pares = pr.groupby("classe").agg(pares=("jaccard", "size"), jaccard=("jaccard", "mean"),
                                        territorio=("territorio", "mean"), dist_km=("dist_km", "median")).reindex(classes)


def razao_estratificada(pr: pd.DataFrame, faixa: str, classe: str) -> float:
    """Jaccard médio da classe ÷ Jaccard médio de 'chapas diferentes', comparando só pares da mesma UF e
    da mesma faixa (de território comum ou de distância). Média ponderada pelo número de pares da classe."""
    g = pr.dropna(subset=[faixa]).groupby(["uf", faixa, "classe"]).jaccard.agg(["mean", "size"]).unstack("classe")
    ok = g[("mean", classe)].notna() & g[("mean", "chapas diferentes")].notna()
    g = g[ok]
    w = g[("size", classe)]
    return (g[("mean", classe)] * w).sum() / (g[("mean", "chapas diferentes")] * w).sum()


estrat = pd.DataFrame({c: {"sem controle": resumo_pares.jaccard[c] / resumo_pares.jaccard["chapas diferentes"],
                           "mesma distância entre as bases": razao_estratificada(pr, "faixa_dist", c),
                           "mesmo território de voto 2022": razao_estratificada(pr, "faixa_terr", c)}
                       for c in classes[:2]}).T
# acaso para a razão com controle: partidos sorteados no estado, classes refeitas
N_SORT_PARES = 300
nulo_estrat = {f: [] for f in ("faixa_dist", "faixa_terr")}
for _ in range(N_SORT_PARES):
    sorteado = D.partido.copy()
    for uf, idx in D.groupby("uf").groups.items():
        sorteado.loc[idx] = rng.permutation(sorteado.loc[idx].to_numpy())
    q = pr.assign(classe=np.where(pr.a.map(sorteado) == pr.b.map(sorteado), "mesmo partido", "chapas diferentes"))
    for f in nulo_estrat:
        nulo_estrat[f].append(razao_estratificada(q, f, "mesmo partido"))
faixa_acaso = {f: np.percentile(v, [2.5, 97.5]) for f, v in nulo_estrat.items()}

txt += [
    "4. Pares de deputados do mesmo estado (camada dinheiro)",
    "   jaccard   = municípios financiados em comum ÷ municípios financiados por pelo menos um dos dois",
    "   território = quanto as votações de 2022 se sobrepõem (0 = votos em lugares diferentes, 1 = mesma distribuição)",
    "   dist_km   = distância entre os centros das bases eleitorais (mediana)",
    resumo_pares.assign(jaccard=resumo_pares.jaccard.round(3), territorio=resumo_pares.territorio.round(3),
                        dist_km=resumo_pares.dist_km.round(0)).to_string(),
    "",
    "   Quantas vezes o par coincide mais no dinheiro do que um par de chapas diferentes:",
    estrat.map(num).to_string(),
    "   (controle: só compara pares do mesmo estado e da mesma faixa — quintil — de distância ou de território)",
    f"   acaso para 'mesmo partido' (partidos sorteados no estado, {N_SORT_PARES} vezes), 95% dos sorteios entre: "
    f"{num(faixa_acaso['faixa_dist'][0])}–{num(faixa_acaso['faixa_dist'][1])} (distância) e "
    f"{num(faixa_acaso['faixa_terr'][0])}–{num(faixa_acaso['faixa_terr'][1])} (território)",
    "",
]

# ---------------------------------------------------------------------------
# 5. Comunidades (Louvain) na projeção do dinheiro: partido ou geografia?
# ---------------------------------------------------------------------------
def pureza(rotulos: np.ndarray, comunidades: np.ndarray) -> float:
    """Fração dos deputados que pertencem ao partido mais comum da própria comunidade."""
    t = pd.crosstab(comunidades, rotulos)
    return t.max(axis=1).sum() / t.values.sum()


linhas_c = []
memb = {}
for uf, (ids, W, _) in P["dinheiro"].items():
    if len(ids) < 8:
        continue
    G = nx.from_numpy_array(W)
    coms = nx.community.louvain_communities(G, weight="weight", seed=SEMENTE)
    c = np.empty(len(ids), dtype=int)
    for n, com in enumerate(sorted(coms, key=len, reverse=True)):
        c[list(com)] = n
    memb[uf] = pd.Series(c, index=ids)
    part = D.partido.reindex(ids).fillna("?").to_numpy()
    pur = pureza(part, c)
    pur_nulo = np.mean([pureza(rng.permutation(part), c) for _ in range(500)])
    lat, lon = base.lat.reindex(ids).to_numpy(), base.lon.reindex(ids).to_numpy()
    i, j = np.triu_indices(len(ids), 1)
    dist = haversine(lat[i], lon[i], lat[j], lon[j])
    mesma_com, mesmo_part = c[i] == c[j], part[i] == part[j]
    linhas_c.append({
        "uf": uf, "deputados": len(ids), "comunidades": len(coms),
        "Q louvain": nx.community.modularity(G, coms, weight="weight"),
        "Q partido": modularidade(W, um_quente(part)),
        "pureza": pur, "pureza acaso": pur_nulo,
        "dist mesma comunidade": np.median(dist[mesma_com]), "dist mesmo partido": np.median(dist[mesmo_part]),
        "dist todos": np.median(dist),
    })
com = pd.DataFrame(linhas_c).set_index("uf").sort_values("deputados", ascending=False)
tot = com.deputados.sum()
txt += [
    "5. Comunidades (Louvain) na projeção do dinheiro, por estado (estados com pelo menos 8 deputados)",
    "   pureza = fração dos deputados que são do partido mais comum da própria comunidade",
    "   dist = distância mediana (km) entre as bases eleitorais dos pares",
    com.assign(**{c: com[c].map(lambda x: num(x, 3)) for c in ["Q louvain", "Q partido"]},
               **{c: com[c].map(pct) for c in ["pureza", "pureza acaso"]},
               **{c: com[c].round(0) for c in ["dist mesma comunidade", "dist mesmo partido", "dist todos"]}).to_string(),
    "",
    f"   média ponderada pelos deputados: Q louvain {num((com['Q louvain'] * com.deputados).sum() / tot, 3)}, "
    f"Q partido {num((com['Q partido'] * com.deputados).sum() / tot, 3)}; "
    f"pureza {pct((com.pureza * com.deputados).sum() / tot)} contra {pct((com['pureza acaso'] * com.deputados).sum() / tot)} no acaso",
    f"   distância entre bases: mesma comunidade {fmt((com['dist mesma comunidade'] * com.deputados).sum() / tot)} km, "
    f"mesmo partido {fmt((com['dist mesmo partido'] * com.deputados).sum() / tot)} km, "
    f"qualquer par {fmt((com['dist todos'] * com.deputados).sum() / tot)} km",
    "",
]

# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def painel_uf(ax, chave, titulo):
    t = R[chave][0].dropna(subset=["razão"]).sort_values("razão")
    y = np.arange(len(t))
    ax.hlines(y, t["acaso 2,5%"], t["acaso 97,5%"], color=CINZA, lw=5, label="95% dos sorteios (acaso)")
    ax.axvline(1, color=TEXTO2, lw=0.8)
    ax.scatter(t["razão"], y, color=AZUL, s=28, zorder=3, label="observado")
    ax.set_yticks(y, t.index)
    ax.set_xlabel("peso entre colegas ÷ esperado ao acaso")
    ax.set_title(titulo, fontsize=10, color=TEXTO, loc="left")
    ax.grid(axis="y", visible=False)


fig, axs = plt.subplots(1, 2, figsize=(10, 6.2), sharey=False)
painel_uf(axs[0], ("dinheiro", "partido"), "Dinheiro: financiam os mesmos municípios?")
painel_uf(axs[1], ("voto forte 2026", "chapa 2026"), "Voto forte 2026: têm voto forte nos mesmos municípios?")
axs[0].legend(loc="lower right", fontsize=8)
fig.suptitle("Colegas de partido (dinheiro) e de chapa (voto), por estado — 1 = igual ao acaso",
             x=0.01, ha="left", fontsize=11, color=TEXTO)
fig.tight_layout()
fig.savefig(FIG / "04_colegas_por_uf.png")
plt.close(fig)

# mapa de um estado grande: cada município pintado pela comunidade (ou partido) que mais manda emenda para ele
UF_MAPA = "MG"
ids = P["dinheiro"][UF_MAPA][0]
cm = memb[UF_MAPA]
mm = M[M.uf == UF_MAPA]
e = din[din.id_camara.isin(ids) & din.cd_ibge.isin(mm.index)].assign(
    comunidade=lambda t: t.id_camara.map(cm), partido=lambda t: t.id_camara.map(D.partido))
fig, axs = plt.subplots(1, 2, figsize=(10, 4.8))
for ax, col, titulo in [(axs[0], "partido", "Partido que mais manda emenda ao município"),
                        (axs[1], "comunidade", "Comunidade (Louvain) que mais manda emenda")]:
    top = e[col].value_counts().index[:3]
    dono = e.groupby(["cd_ibge", col]).valor.sum().reset_index().sort_values("valor").drop_duplicates("cd_ibge", keep="last") \
        .set_index("cd_ibge")[col].reindex(mm.index)
    ax.scatter(mm.longitude, mm.latitude, s=5, color=GRADE, zorder=1)
    outros = dono.notna() & ~dono.isin(top)
    ax.scatter(mm.longitude[outros], mm.latitude[outros], s=5, color=CINZA, zorder=2, label="outros")
    for g, cor in zip(top, [AZUL, LARANJA, VERDE_AGUA]):
        sel = dono == g
        nome_g = g if col == "partido" else f"comunidade {g + 1}"
        ax.scatter(mm.longitude[sel], mm.latitude[sel], s=6, color=cor, zorder=3, label=f"{nome_g} ({sel.sum()} mun.)")
    ax.set_title(titulo, fontsize=10, color=TEXTO, loc="left")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.legend(loc="lower left", fontsize=8, markerscale=2.5)
fig.suptitle(f"{UF_MAPA}: as comunidades do dinheiro desenham regiões; os partidos se misturam pelo estado",
             x=0.01, ha="left", fontsize=11, color=TEXTO)
fig.tight_layout()
fig.savefig(FIG / f"04_mapa_{UF_MAPA}.png")
plt.close(fig)

pd.concat({f"{c} / {g}": R[(c, g)][0] for c, g in testes}, names=["teste"]).round(4).to_csv(RESULTADOS / "04_por_uf.csv")
def r(chave):
    return R[chave][2] / R[chave][1].mean()


ma = P["dinheiro"]["MA"]
part_ma = D.partido.reindex(ma[0]).to_numpy()
iu, ju = np.triu_indices(len(ma[0]), 1)
pl_ma = ma[1][iu, ju][(part_ma[iu] == "PL") & (part_ma[ju] == "PL")]
uma_com = (com.comunidades == 1).sum()
d_com, d_par, d_tod = ((com[c] * com.deputados).sum() / tot for c in ["dist mesma comunidade", "dist mesmo partido", "dist todos"])
txt += [
    "CONCLUSÕES",
    "",
    f"1. Dinheiro e partido: colegas de partido financiam os mesmos municípios {num(r(('dinheiro', 'partido')))}× o que o acaso daria",
    f"   ({pct(R[('dinheiro', 'partido')][2])} do peso da projeção fica entre colegas; ao acaso, {pct(R[('dinheiro', 'partido')][1].mean())}). É um efeito pequeno e",
    f"   concentrado: só {(t_din['vs acaso'] == 'acima').sum()} dos {len(t_din)} estados ficam acima do acaso sozinhos (com {len(t_din)} testes, 1 ou 2",
    "   passariam por sorte; o resultado firme é o nacional). O maior caso é o MA, puxado pelo PL:",
    f"   os {int((part_ma == 'PL').sum())} deputados do PL-MA têm, por par, {num(pl_ma.mean(), 0)} municípios financiados em comum, contra",
    f"   {num(ma[1][iu, ju].mean(), 0)} entre dois deputados quaisquer do estado.",
    f"2. Não é só geografia: comparando pares do mesmo estado com bases à mesma distância, colegas de partido ainda",
    f"   coincidem {num(estrat.loc['mesmo partido', 'mesma distância entre as bases'])}× mais que pares de chapas diferentes ({num(estrat.loc['mesmo partido', 'mesmo território de voto 2022'])}× com o mesmo território de voto).",
    f"   Com partidos sorteados, essa razão fica entre {num(faixa_acaso['faixa_dist'][0])} e {num(faixa_acaso['faixa_dist'][1])}: o efeito do partido é real, embora pequeno.",
    f"3. A federação não junta: parceiros de federação de partidos diferentes coincidem {num(estrat.loc['mesma federação', 'mesma distância entre as bases'])}× (mesma distância)",
    "   e " + num(estrat.loc['mesma federação', 'mesmo território de voto 2022']) + "× (mesmo território) — igual a pares de chapas diferentes.",
    f"4. Voto: colegas de chapa em 2026 têm voto forte nos mesmos municípios {num(r(('voto forte 2026', 'chapa 2026')))}× o acaso, o que é",
    f"   indistinguível do acaso. Nenhum estado fica acima e {(t_voto['vs acaso'] == 'abaixo').sum()} ficam abaixo ("
    + ", ".join(t_voto.index[t_voto['vs acaso'] == 'abaixo']) + "). Isso sugere colegas que dividem o território",
    "   nesses estados, mas é sinal fraco: 1 ou 2 estados ficariam abaixo por sorte.",
    f"   Em 2022 a sobreposição foi um pouco maior ({num(r(('voto forte 2022', 'chapa 2022')))}× por chapa).",
    f"5. Comunidades: a rede de co-financiamento é pouco modular (Q médio {num((com['Q louvain'] * com.deputados).sum() / tot, 3)}; em {uma_com} dos {len(com)} estados",
    "   o Louvain não acha mais de uma comunidade). As comunidades que existem não seguem partido (pureza",
    f"   {pct((com.pureza * com.deputados).sum() / tot)}, contra {pct((com['pureza acaso'] * com.deputados).sum() / tot)} com partidos sorteados). Elas seguem região: pares da mesma comunidade têm bases a",
    f"   {fmt(d_com)} km (mediana), contra {fmt(d_tod)} km de um par qualquer e {fmt(d_par)} km de colegas de partido. Em MG, as três",
    "   maiores comunidades desenham o sul, o norte/centro e o leste do estado.",
    "6. Em resumo: a emenda individual é decisão regional e de cada deputado. O partido pesa pouco (~10% acima do",
    "   acaso, em poucos estados) e a federação não pesa.",
    "",
]
txt.append(f"Figuras: resultados/figuras/04_colegas_por_uf.png e 04_mapa_{UF_MAPA}.png")
salvar("\n".join(txt), "04_partidos.txt")
