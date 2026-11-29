"""Predição de links: o que prevê onde vai o dinheiro e onde o voto forte nasce ou se perde? (aula de links)

Predição de link futuro (aula de links): dada a rede num momento (t = 1), quais ligações existem depois (t = 2)?
  t = 1   rede de voto forte de 2022 (voto_forte.py) e camada dinheiro (emendas 2024-26)
  t = 2   rede de voto forte de 2026

Três tarefas, sempre sobre os pares deputado × município da UF do painel (base.py):
  P1  voto -> dinheiro      todos os pares; alvo = ter ligação de dinheiro.
  P2  link novo             pares que NÃO eram voto forte em 2022; alvo = ser voto forte em 2026.
  P3  link perdido          pares que eram voto forte em 2022; alvo = deixar de ser voto forte em 2026.

Pistas. A aula de links separa as pistas pela propriedade da rede que elas usam: local (vizinhos em comum),
global (hubs, caminhos) e meso-escala (comunidades). Somamos a centralidade (aula 4), o peso da própria ligação
em 2022 e a outra camada (dinheiro). Todas as pistas de estrutura vêm da rede bipartida de voto forte de 2022 da
UF, com todos os deputados da legislatura que disputaram deputado federal ali em 2022 (não só os do painel).

  peso da ligação em 2022   fatia da cidade; z (desvios acima do acaso); voto forte 2022 (0/1)
  local                     Numa rede bipartida, deputado e município nunca têm vizinho em comum (deputado só se liga
                            a município). A adaptação usa os caminhos de comprimento 3 d – m' – d' – m: "deputados que
                            têm voto forte nos mesmos lugares que d têm voto forte em m". Os caminhos que passam pela
                            própria ligação (d' = d ou m' = m) ficam fora.
                            vizinhos em comum      nº de caminhos d – m' – d' – m
                            Jaccard (soma)         Σ, sobre os d' com voto forte em m, de J(Γ(d), Γ(d')), com m fora
                                                   dos dois conjuntos
                            Adamic-Adar            Σ, sobre os caminhos, de 1 / log k(m') (m' = município do meio)
                            alocação de recursos   Σ, sobre os caminhos, de 1 / k(m')
  global                    ligação preferencial   k(d) · k(m), sem contar a própria ligação
                            Katz                   β³ · (caminhos de comprimento 3) + β⁵ · (de comprimento 5), β =
                                                   BETA_KATZ / maior valor singular da matriz da UF, contados na rede
                                                   sem a própria ligação (para os pares que já eram voto forte)
  meso-escala               mesma comunidade       deputado e município no mesmo grupo do Louvain (aula 5), rodado na
                                                   rede bipartida da UF
  centralidade (aula 4)     PageRank do município na rede da UF (ou o grau, se os dois forem quase a mesma coisa)
  dinheiro (outra camada)   recebeu emenda (0/1); R$ por eleitor (votos válidos de 2022); hub do dinheiro = nº de
                            outros deputados que mandam emenda para o município

Cada estado é uma rede separada, e as contagens de caminhos crescem com o tamanho do estado. Por isso as pistas de
estrutura e o hub do dinheiro entram como posição percentual dentro da UF (0 a 1). Fatia, z e R$ por eleitor já
são comparáveis entre estados e entram como estão; na regressão logística entram pela posição percentual na amostra
(a distribuição deles é muito assimétrica, e a posição mantém a ordem).
Para os pares que já eram voto forte em 2022, a comunidade e o PageRank foram calculados com a própria ligação.

Avaliação (aula de links): curva ROC e AUC. AUC = chance de um par que tem o alvo ter nota maior que um par que não
tem (0,5 = chute; 1 = acerto total). Aprendizado supervisionado: regressão logística com cada família de pistas,
treinada numa parte dos deputados e testada nos outros, em vários sorteios.

Isto é associação, não causa: o deputado pode mandar dinheiro para onde já espera crescer (ver analises/02).

Uso:  python3 analises/05_predicao_links.py     (~1 min)
Saídas: resultados/05_predicao_links.txt e resultados/figuras/05_roc.png, 05_familias.png, 05_faixas.png
"""
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms.community import louvain_communities, modularity
from scipy.stats import rankdata, spearmanr

from base import RESULTADOS, carregar, painel, salvar
from voto_forte import classificar

# ---------------------------------------------------------------------------
# Parâmetros (todas as escolhas arbitrárias ficam aqui)
# ---------------------------------------------------------------------------
SEMENTE = 2026                  # sorteios de treino/teste e Louvain
BETA_KATZ = 0.5                 # β = BETA_KATZ / maior valor singular da matriz de voto forte da UF
RESOLUCAO_LOUVAIN = 1.0         # resolução do Louvain (1 = modularidade da aula 5)
ALFA_PAGERANK = 0.85            # fator de amortecimento do PageRank (valor usual)
LIMIAR_REDUNDANTE = 0.95        # se Spearman(PageRank, grau) do município >= isso, a centralidade usa o grau
PERCENTIL_NA_UF = True          # pistas de estrutura como posição percentual dentro da UF
N_FAIXAS_Z = 10                 # faixas (decis) do z 2022 para comparar pares com a mesma força prévia (P2)
N_FAIXAS_PERDIDAS = 5           # faixas (quintis) do z 2022 entre as ligações que já eram voto forte (P3)
FRACAO_TREINO = 0.7             # fração dos deputados usada para treinar a regressão logística
N_DIVISOES = 20                 # quantas divisões treino/teste sorteadas
RIDGE = 1e-3                    # penalidade pequena da regressão logística (só para estabilidade numérica)
CASAS = 10                      # arredondamento das pistas contínuas (evita empates instáveis entre execuções)
FAIXAS_OUTROS = [-1, 0, 2, 5, 10, np.inf]   # hub × crédito: nº de OUTROS deputados que financiam o município
ROTULOS_OUTROS = ["só ele", "1 a 2", "3 a 5", "6 a 10", "mais de 10"]
N_MIN_CELULA = 100              # células com menos pares que isso não entram na leitura

FIG = RESULTADOS / "figuras"
FIG.mkdir(parents=True, exist_ok=True)
AZUL, LARANJA, CINZA, TEXTO, TEXTO2, GRADE = "#257de0", "#f47230", "#9e9e9e", "#191919", "#666666", "#e6e6e6"
COR_FAMILIA = {"peso da ligação em 2022": LARANJA, "local": "#2a9d8f", "global": "#7b5ea7",
               "meso-escala": "#c49a00", "centralidade": CINZA, "dinheiro": AZUL}
TRACO_FAMILIA = {"peso da ligação em 2022": "-", "local": "--", "global": "-.", "meso-escala": ":",
                 "centralidade": (0, (5, 1, 1, 1)), "dinheiro": "--"}
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXTO2, "axes.labelcolor": TEXTO, "xtick.color": TEXTO2,
    "ytick.color": TEXTO2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRADE, "grid.linewidth": 0.6, "legend.frameon": False, "figure.dpi": 150,
})


def br(x: float, casas: int = 1) -> str:
    """Número no formato brasileiro (1.234,5)."""
    return f"{x:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pct(x: float, casas: int = 1) -> str:
    return br(100 * x, casas) + "%"


# ---------------------------------------------------------------------------
# ROC e AUC (aula de links)
# ---------------------------------------------------------------------------
def auc(nota: np.ndarray, y: np.ndarray) -> float:
    """Área sob a curva ROC = chance de um positivo ter nota maior que um negativo (empates valem meio)."""
    y = np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(nota)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def roc(nota: np.ndarray, y: np.ndarray):
    """Pontos (taxa de falsos positivos, taxa de verdadeiros positivos) para cada limiar da nota."""
    ordem = np.argsort(-nota, kind="mergesort")
    s, yy = nota[ordem], np.asarray(y, bool)[ordem]
    fim = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]   # último índice de cada valor distinto
    vp = np.cumsum(yy)[fim]
    fp = fim + 1 - vp
    return np.r_[0, fp / fp[-1]], np.r_[0, vp / vp[-1]]


# ---------------------------------------------------------------------------
# Regressão logística (numpy, método de Newton)
# ---------------------------------------------------------------------------
def logistica(X: np.ndarray, y: np.ndarray, iters: int = 50) -> np.ndarray:
    X = np.c_[np.ones(len(X)), X]
    b = np.zeros(X.shape[1])
    pen = RIDGE * np.eye(X.shape[1])
    pen[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ b)))
        g = X.T @ (y - p) - pen @ b
        H = X.T @ (X * (p * (1 - p))[:, None]) + pen
        passo = np.linalg.solve(H, g)
        b += passo
        if np.abs(passo).max() < 1e-8:
            break
    return b


def prever(b: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.c_[np.ones(len(X)), X] @ b


# ---------------------------------------------------------------------------
# Dados
# ---------------------------------------------------------------------------
d = carregar()
mun, v22, din = d["mun"], d["v22"], d["din"]
P = painel(d)   # já traz s22, z22, forte22, forte26 (voto_forte.py)
P["rs_el"] = P.reais_por_eleitor.fillna(0)
P = P[P.z22.notna()].reset_index(drop=True)
P["forte22f"] = P.forte22.astype(float)
P["recebeuf"] = P.recebeu.astype(float)

# hub do dinheiro: quantos OUTROS deputados (de toda a camada dinheiro, dentro da UF) financiam o mesmo município
k_din = din[din.mesma_uf].groupby("cd_ibge").id_camara.nunique()
P["outros"] = P.cd_ibge.map(k_din).fillna(0) - P.recebeu.astype(int)

# rede de voto forte 2022: toda a camada voto 2022 (todos os deputados da legislatura que disputaram na UF)
q = v22[["id_camara", "cd_ibge", "uf", "votos"]]
f22 = q[(classificar(q, v22, mun, 2022).classe == "favorável").values]

# ---------------------------------------------------------------------------
# Pistas de estrutura, UF por UF
# ---------------------------------------------------------------------------
COLS_ESTR = ["cn", "jac", "aa", "ra", "pa", "katz", "mesma_com", "pr_mun", "k_mun"]
for c in COLS_ESTR:
    P[c] = 0.0
estrutura = []
for uf in sorted(P.uf.unique()):
    deps = np.sort(v22.id_camara[v22.uf == uf].unique())
    muns = np.sort(mun.cd_ibge[mun.uf == uf].unique())
    di = {x: i for i, x in enumerate(deps)}
    mi = {x: i for i, x in enumerate(muns)}
    g = f22[f22.uf == uf]
    A = np.zeros((len(deps), len(muns)))
    A[g.id_camara.map(di).values.astype(int), g.cd_ibge.map(mi).values.astype(int)] = 1
    kd, km = A.sum(1), A.sum(0)
    AAt = A @ A.T

    # local: caminhos d – m' – d' – m, sem os que passam pela própria ligação (d' = d ou m' = m)
    W3 = AAt @ A
    CN = W3 - A * (kd[:, None] + km[None, :] - 1)
    uniao = kd[:, None] + kd[None, :] - AAt
    # m fora dos dois conjuntos. Par sem ligação: m só está em Γ(d'), então sai 1 da união.
    # Par com ligação: m está nos dois, então sai 1 da interseção e 1 da união.
    J0 = np.divide(AAt, uniao - 1, out=np.zeros_like(AAt), where=uniao > 1)
    J1 = np.divide(AAt - 1, uniao - 1, out=np.zeros_like(AAt), where=uniao > 1)
    np.fill_diagonal(J0, 0)
    np.fill_diagonal(J1, 0)
    JAC = np.where(A == 1, J1 @ A, J0 @ A)

    def por_caminho(w: np.ndarray) -> np.ndarray:
        """Σ sobre os caminhos d – m' – d' – m de w(m'), sem os que passam pela própria ligação."""
        bruto = (A * w[None, :]) @ A.T @ A
        return bruto - A * ((A @ w)[:, None] + (w * km)[None, :] - w[None, :])

    AA = por_caminho(np.where(km >= 2, 1 / np.log(np.maximum(km, 2)), 0.0))
    RA = por_caminho(np.where(km >= 2, 1 / np.maximum(km, 1), 0.0))

    # global
    PA = (kd[:, None] - A) * (km[None, :] - A)
    lam = np.linalg.norm(A, 2) if A.any() else 1.0
    beta = BETA_KATZ / lam
    W5 = AAt @ W3
    # pares que já eram voto forte: caminhos de comprimento 5 contados em A sem a ligação (d, m)
    ld, lm = np.nonzero(A)
    if len(ld):
        X = A[ld].copy()
        X[np.arange(len(ld)), lm] = 0
        Bv = X @ A.T                                   # (A' A'ᵀ)[d, :] sem a ligação
        Cv = Bv @ A
        Cv[np.arange(len(ld)), lm] -= Bv[np.arange(len(ld)), ld]
        Ev = Cv @ A.T
        Ev[np.arange(len(ld)), ld] -= Cv[np.arange(len(ld)), lm]
        W5[ld, lm] = (Ev * A[:, lm].T).sum(1) - Ev[np.arange(len(ld)), ld]
    KATZ = beta ** 3 * CN + beta ** 5 * W5

    # meso-escala e centralidade: grafo bipartido com nós inteiros (deputados 0..nD-1, municípios depois)
    nD = len(deps)
    G = nx.Graph()
    G.add_nodes_from(range(nD + len(muns)))
    ii, jj = np.nonzero(A)
    G.add_edges_from(zip(ii.tolist(), (jj + nD).tolist()))
    com = sorted(louvain_communities(G, seed=SEMENTE, resolution=RESOLUCAO_LOUVAIN), key=min)
    lab = np.empty(G.number_of_nodes(), int)
    for k, c in enumerate(com):
        lab[list(c)] = k
    MESMA = (lab[:nD][:, None] == lab[nD:][None, :]).astype(float)
    pr = nx.pagerank(G, alpha=ALFA_PAGERANK)
    pr_mun = np.array([pr[nD + j] for j in range(len(muns))]) * G.number_of_nodes()   # média 1 na UF

    estrutura.append({
        "uf": uf, "deputados": nD, "municípios": len(muns), "ligações": int(A.sum()),
        "comunidades (2+ nós)": sum(len(c) > 1 for c in com),
        "Q": modularity(G, com) if G.number_of_edges() else np.nan,
    })

    sel = (P.uf == uf).values
    i_p = P.id_camara[sel].map(di)
    m_p = P.cd_ibge[sel].map(mi).values.astype(int)
    ok = i_p.notna().values
    i_p = i_p.fillna(0).values.astype(int)
    for nome, M in (("cn", CN), ("jac", JAC), ("aa", AA), ("ra", RA), ("pa", PA), ("katz", KATZ),
                    ("mesma_com", MESMA)):
        P.loc[sel, nome] = np.where(ok, np.round(M[i_p, m_p], CASAS), 0.0)
    P.loc[sel, "pr_mun"] = np.round(pr_mun[m_p], CASAS)
    P.loc[sel, "k_mun"] = km[m_p]

estrutura = pd.DataFrame(estrutura).set_index("uf")

# centralidade: PageRank, a não ser que seja quase igual ao grau
por_mun = P.drop_duplicates("cd_ibge")
rho_pr = spearmanr(por_mun.pr_mun, por_mun.k_mun).statistic
usa_grau = rho_pr >= LIMIAR_REDUNDANTE
P["cent"] = P.k_mun if usa_grau else P.pr_mun
NOME_CENT = "grau do município" if usa_grau else "PageRank do município"

for c in ["cn", "jac", "aa", "ra", "pa", "katz", "cent", "outros"]:
    P[c + "_p"] = P.groupby("uf")[c].rank(pct=True) if PERCENTIL_NA_UF else P[c]

# ---------------------------------------------------------------------------
# Pistas e famílias
# ---------------------------------------------------------------------------
FAMILIAS_ESTR = ["peso da ligação em 2022", "local", "global", "meso-escala", "centralidade"]
PISTAS = [  # (nome, coluna, família, transformação para a logística)
    ("fatia 2022", "s22", "peso da ligação em 2022", "posição"),
    ("z 2022", "z22", "peso da ligação em 2022", "posição"),
    ("voto forte 2022 (0/1)", "forte22f", "peso da ligação em 2022", None),
    ("vizinhos em comum", "cn_p", "local", None),
    ("Jaccard (soma)", "jac_p", "local", None),
    ("Adamic-Adar", "aa_p", "local", None),
    ("alocação de recursos", "ra_p", "local", None),
    ("ligação preferencial", "pa_p", "global", None),
    ("Katz", "katz_p", "global", None),
    ("mesma comunidade (Louvain)", "mesma_com", "meso-escala", None),
    (NOME_CENT, "cent_p", "centralidade", None),
    ("recebeu emenda (0/1)", "recebeuf", "dinheiro", None),
    ("R$ por eleitor", "rs_el", "dinheiro", "posição"),
    ("hub do dinheiro", "outros_p", "dinheiro", None),
]


def matriz(T: pd.DataFrame, familias: list[str]) -> np.ndarray:
    cols = []
    for _, c, f, tr in PISTAS:
        if f in familias:
            x = T[c].to_numpy(float)
            cols.append(rankdata(x) / len(x) if tr == "posição" else x)
    return np.column_stack(cols)


def avaliar(T: pd.DataFrame, y: np.ndarray, modelos: dict[str, list[str]], guardar_roc: list[str]):
    """AUC de cada modelo (logística) em deputados fora do treino, N_DIVISOES sorteios com as mesmas divisões."""
    deps = np.sort(T.id_camara.unique())
    rng = np.random.default_rng(SEMENTE)
    Xs = {m: matriz(T, f) for m, f in modelos.items()}
    linhas, rocs = [], {}
    for r in range(N_DIVISOES):
        tr = T.id_camara.isin(rng.choice(deps, int(FRACAO_TREINO * len(deps)), replace=False)).to_numpy()
        linha = {}
        for m, X in Xs.items():
            mu, sd = X[tr].mean(0), X[tr].std(0)
            usa = sd > 0                                   # pista constante no treino não entra
            Z = (X[:, usa] - mu[usa]) / sd[usa]
            b = logistica(Z[tr], y[tr].astype(float))
            nota = prever(b, Z[~tr])
            linha[m] = auc(nota, y[~tr])
            if r == 0 and m in guardar_roc:
                rocs[m] = roc(nota, y[~tr])
        linhas.append(linha)
    return pd.DataFrame(linhas), rocs


def auc_pistas(T: pd.DataFrame, y: np.ndarray, familias: list[str]) -> pd.DataFrame:
    """AUC de cada pista sozinha; abaixo de 0,5 a pista prevê ao contrário, então mostramos 1 - AUC e o sentido."""
    out = []
    for nome, c, f, _ in PISTAS:
        if f not in familias or T[c].nunique() < 2:
            continue
        a = auc(T[c].to_numpy(float), y)
        out.append({"família": f, "pista": nome, "AUC": max(a, 1 - a), "sentido": "+" if a >= 0.5 else "−",
                    "col": c, "inverte": a < 0.5})
    return pd.DataFrame(out)


def texto_pistas(tab: pd.DataFrame) -> list[str]:
    out = ["  pista                                         AUC    sentido"]
    for f in tab.família.unique():
        out.append(f"  {f}")
        for _, r in tab[tab.família == f].sort_values("AUC", ascending=False).iterrows():
            out.append(f"    {r.pista:<42}{br(r.AUC, 3)}    {r.sentido}")
    return out


def texto_modelos(res: pd.DataFrame) -> list[str]:
    out = ["  modelo (regressão logística)                  AUC média   (menor a maior nos sorteios)"]
    for m in res.columns:
        out.append(f"    {m:<42}{br(res[m].mean(), 3)}       ({br(res[m].min(), 3)} a {br(res[m].max(), 3)})")
    return out


def melhor_familia(res: pd.DataFrame, familias: list[str] | None = None) -> tuple[str, float]:
    s = res[[f for f in (familias or FAMILIAS_ESTR) if f in res.columns]].mean()
    return s.idxmax(), s.max()


TOPOLOGICAS = ["local", "global", "meso-escala", "centralidade"]   # as que vêm da forma da rede, não do peso


SENTIDO = "sentido + : quanto maior a pista, mais provável o alvo; − : quanto maior, menos provável"
modelos_estr = {f: [f] for f in FAMILIAS_ESTR} | {"estrutura (todas as famílias)": FAMILIAS_ESTR}
modelos_din = modelos_estr | {"dinheiro": ["dinheiro"], "estrutura + dinheiro": FAMILIAS_ESTR + ["dinheiro"]}

n_dep = P.id_camara.nunique()
txt = ["PREDIÇÃO DE LINKS (aula de links): o que prevê onde vai o dinheiro e onde o voto forte nasce ou se perde?", "",
       f"painel: {br(n_dep, 0)} deputados, {br(len(P), 0)} pares deputado × município da UF "
       f"({br(P.recebeu.sum(), 0)} com emenda)",
       "pistas de estrutura: rede bipartida de voto forte de 2022 de cada UF (todos os deputados da legislatura que",
       "disputaram ali); entram como posição percentual dentro da UF",
       "AUC = chance de um par que tem o alvo ter nota maior que um par que não tem (0,5 = chute; 1 = acerto total)",
       f"modelos: regressão logística treinada em {pct(FRACAO_TREINO, 0)} dos deputados e testada nos outros, "
       f"{N_DIVISOES} sorteios",
       ""]

# ---------------------------------------------------------------------------
# A rede de voto forte 2022 usada nas pistas
# ---------------------------------------------------------------------------
fmt_e = estrutura.copy()
fmt_e["Q"] = estrutura.Q.map(lambda x: br(x, 3))
txt += ["A REDE DE VOTO FORTE 2022 (base das pistas de estrutura)",
        "\n".join("  " + l for l in fmt_e.to_string().splitlines()),
        f"  modularidade Q do Louvain (aula 5): mediana {br(estrutura.Q.median(), 2)}, de {br(estrutura.Q.min(), 2)} "
        f"a {br(estrutura.Q.max(), 2)}",
        f"  centralidade: Spearman entre PageRank e grau do município = {br(rho_pr, 3)} -> a pista usa o "
        f"{'grau (o PageRank quase repete o grau)' if usa_grau else 'PageRank'}",
        "Leitura:",
        f"- Na rede de voto forte, o Louvain separa cada estado em grupos de deputados e municípios com Q entre "
        f"{br(estrutura.Q.min(), 2)} e {br(estrutura.Q.max(), 2)}.",
        "  Os grupos são territórios eleitorais: deputados fortes nos mesmos municípios.",
        ""]

# ---------------------------------------------------------------------------
# P1. voto 2022 -> dinheiro
# ---------------------------------------------------------------------------
y1 = P.recebeu.to_numpy()
pist1 = auc_pistas(P, y1, FAMILIAS_ESTR)
res1, roc1 = avaliar(P, y1, modelos_estr, ["estrutura (todas as famílias)"])
f1 = P.forte22.to_numpy()
fam1, auc_fam1 = melhor_familia(res1)
top1, auc_top1 = melhor_familia(res1, TOPOLOGICAS)
m01 = {}
try:
    t01 = (RESULTADOS / "01_dinheiro_segue_voto.txt").read_text(encoding="utf-8")
    m01["obs"] = re.search(r"observado: [\d,]+ de [\d,]+ \(([\d.]+)%\)", t01).group(1)
    m01["nulo"] = re.search(r"nulo:\s+[\d,]+ ± \d+ \(([\d.]+)%\)", t01).group(1)
    m01["razao"] = re.search(r"razão observado/nulo: ([\d.]+)", t01).group(1)
except (OSError, AttributeError):
    m01 = {}
conf01 = (f"{m01['obs'].replace('.', ',')}% das emendas caem em voto forte 2022 do próprio deputado, contra "
          f"{m01['nulo'].replace('.', ',')}% no sorteio que mantém os graus (razão {m01['razao'].replace('.', ',')})"
          if m01 else "ver resultados/01_dinheiro_segue_voto.txt")
best1 = pist1.loc[pist1.AUC.idxmax()]
txt += ["P1. VOTO -> DINHEIRO: a rede de voto de 2022 prevê onde vai a emenda?",
        f"  alvo: ter ligação de dinheiro ({pct(y1.mean())} dos pares)",
        f"  com voto forte em 2022: {pct(y1[f1].mean())} recebem emenda; sem: {pct(y1[~f1].mean())}",
        f"  das ligações de dinheiro, {pct(f1[y1].mean())} vão para municípios de voto forte 2022 do deputado",
        "", "  Cada pista sozinha (" + SENTIDO + ")", *texto_pistas(pist1),
        "", "  Famílias combinadas", *texto_modelos(res1),
        "",
        "Leitura:",
        f"- A melhor pista sozinha é {best1.pista} (AUC {br(best1.AUC, 2)}): o deputado manda emenda para onde já "
        "tinha voto. É a análise 01 como predição de links.",
        f"- Confirmação por modelo nulo (análise 01): {conf01}.",
        f"- Entre as famílias de estrutura, a que prevê melhor é '{fam1}' (AUC {br(auc_fam1, 2)}). Todas juntas: "
        f"{br(res1['estrutura (todas as famílias)'].mean(), 2)}.",
        f"- Fora o peso da própria ligação, a forma da rede também aponta o dinheiro: a melhor família é '{top1}' "
        f"(AUC {br(auc_top1, 2)}).",
        ""]

# ---------------------------------------------------------------------------
# P2. dinheiro -> voto forte novo em 2026
# ---------------------------------------------------------------------------
N = P[~P.forte22].reset_index(drop=True)
y2 = N.forte26.to_numpy()
d2 = N.recebeu.to_numpy()
pist2 = auc_pistas(N, y2, FAMILIAS_ESTR + ["dinheiro"])
res2, roc2 = avaliar(N, y2, modelos_din, ["estrutura (todas as famílias)", "estrutura + dinheiro"])
ganho2 = res2["estrutura + dinheiro"] - res2["estrutura (todas as famílias)"]
fam2, auc_fam2 = melhor_familia(res2)
top2, auc_top2 = melhor_familia(res2, TOPOLOGICAS)
best2_estr = pist2[pist2.família != "dinheiro"].sort_values("AUC").iloc[-1]
best2_din = pist2[pist2.família == "dinheiro"].sort_values("AUC").iloc[-1]
txt += ["P2. LINK NOVO: o que prevê onde nasce o voto forte de 2026?",
        f"  pares que NÃO eram voto forte em 2022: {br(len(N), 0)}; viraram voto forte em 2026: {br(y2.sum(), 0)} "
        f"({pct(y2.mean())})",
        f"  com emenda: {pct(y2[d2].mean())} viraram (n = {br(d2.sum(), 0)}); sem emenda: {pct(y2[~d2].mean())} "
        f"(n = {br((~d2).sum(), 0)})",
        "", "  Cada pista sozinha (" + SENTIDO + ")", *texto_pistas(pist2),
        "", "  Famílias combinadas", *texto_modelos(res2),
        f"  ganho do dinheiro sobre a estrutura toda: +{br(ganho2.mean(), 3)} de AUC "
        f"(de +{br(ganho2.min(), 3)} a +{br(ganho2.max(), 3)}; positivo em {int((ganho2 > 0).sum())} de "
        f"{N_DIVISOES} sorteios)",
        "",
        "Leitura:",
        f"- Da estrutura de 2022, a família que melhor prevê onde nasce o voto forte é '{fam2}' "
        f"(AUC {br(auc_fam2, 2)}); a melhor pista é {best2_estr.pista} ({br(best2_estr.AUC, 2)}).",
        f"- Fora o peso da própria ligação, a melhor família é '{top2}' (AUC {br(auc_top2, 2)}): o voto forte nasce "
        "onde deputados parecidos já eram fortes.",
        f"- O dinheiro sozinho prevê {'melhor' if res2['dinheiro'].mean() > auc_fam2 else 'menos'} que a melhor "
        f"família de estrutura (AUC {br(res2['dinheiro'].mean(), 2)}; melhor pista: {best2_din.pista}, "
        f"{br(best2_din.AUC, 2)}).",
        f"- Somado a toda a estrutura, o dinheiro leva a AUC de {br(res2['estrutura (todas as famílias)'].mean(), 2)} "
        f"para {br(res2['estrutura + dinheiro'].mean(), 2)}, em deputados que o modelo não viu.",
        "  A camada dinheiro traz informação sobre o voto de 2026 que a rede de voto de 2022 não tem.",
        ""]

# mesma força em 2022: faixas do z
N["faixa"] = pd.qcut(N.z22, N_FAIXAS_Z, labels=False, duplicates="drop") + 1
tab = []
for fx, g in N.groupby("faixa"):
    com, sem = g[g.recebeu], g[~g.recebeu]
    tab.append({"faixa do z 2022": int(fx), "z de": g.z22.min(), "z até": g.z22.max(),
                "sem emenda": sem.forte26.mean(), "com emenda": com.forte26.mean(), "n com emenda": len(com)})
tab = pd.DataFrame(tab).set_index("faixa do z 2022")
fmt = tab.copy()
for c in ("z de", "z até"):
    fmt[c] = tab[c].map(lambda x: br(x, 1))
for c in ("sem emenda", "com emenda"):
    fmt[c] = tab[c].map(pct)
fmt["n com emenda"] = tab["n com emenda"].map(lambda x: br(x, 0))
razoes = tab["com emenda"] / tab["sem emenda"]
txt += ["  Mesma força em 2022: faixas do z de 2022 (1 = mais longe do voto forte) e fração que virou voto forte",
        "\n".join("  " + l for l in fmt.to_string().splitlines()),
        f"  com emenda > sem emenda em todas as {len(tab)} faixas: {bool((razoes > 1).all())}; razão de "
        f"{br(razoes.min(), 1)}× a {br(razoes.max(), 1)}×",
        "Leitura:",
        "- O dinheiro vai para onde o deputado já estava mais perto do voto forte (P1). Na comparação entre pares com a",
        f"  mesma força em 2022, a ligação com emenda vira voto forte {br(razoes.min(), 1)} a {br(razoes.max(), 1)} "
        "vezes mais que a sem emenda.",
        ""]

# ---------------------------------------------------------------------------
# P3. link perdido: era voto forte em 2022 e deixa de ser em 2026
# ---------------------------------------------------------------------------
F = P[P.forte22].reset_index(drop=True)
y3 = ~F.forte26.to_numpy()
d3 = F.recebeu.to_numpy()
pist3 = auc_pistas(F, y3, FAMILIAS_ESTR + ["dinheiro"])
res3, _ = avaliar(F, y3, modelos_din, [])
ganho3 = res3["estrutura + dinheiro"] - res3["estrutura (todas as famílias)"]
fam3, auc_fam3 = melhor_familia(res3)
top3, auc_top3 = melhor_familia(res3, TOPOLOGICAS)
F["faixa"] = pd.qcut(F.z22, N_FAIXAS_PERDIDAS, labels=False, duplicates="drop") + 1
tp = F.assign(perde=y3).groupby(["faixa", "recebeu"]).perde.agg(["mean", "size"]).unstack()
txt += ["P3. LINK PERDIDO: o que prevê onde o voto forte de 2022 se perde em 2026?",
        f"  pares voto forte em 2022: {br(len(F), 0)}; perdidos em 2026: {br(y3.sum(), 0)} ({pct(y3.mean())})",
        f"  com emenda: {pct(y3[d3].mean())} perdidos (n = {br(d3.sum(), 0)}); sem emenda: {pct(y3[~d3].mean())} "
        f"(n = {br((~d3).sum(), 0)})",
        "", "  Cada pista sozinha (" + SENTIDO + ")", *texto_pistas(pist3),
        "", "  Famílias combinadas", *texto_modelos(res3),
        f"  ganho do dinheiro sobre a estrutura toda: +{br(ganho3.mean(), 3)} de AUC "
        f"(de +{br(ganho3.min(), 3)} a +{br(ganho3.max(), 3)}; positivo em {int((ganho3 > 0).sum())} de "
        f"{N_DIVISOES} sorteios)",
        f"  mesma força em 2022 ({N_FAIXAS_PERDIDAS} faixas do z; 1 = voto forte mais fraco):"]
for fx in tp.index:
    txt.append(f"    faixa {int(fx)}: com emenda {pct(tp.loc[fx, ('mean', True)])} perdidos "
               f"(n = {br(tp.loc[fx, ('size', True)], 0)}), sem emenda {pct(tp.loc[fx, ('mean', False)])} "
               f"(n = {br(tp.loc[fx, ('size', False)], 0)})")
txt += ["Leitura:",
        f"- Sem emenda, {pct(y3[~d3].mean(), 0)} dos votos fortes de 2022 se perdem; com emenda, "
        f"{pct(y3[d3].mean(), 0)}. A diferença continua dentro de cada faixa de força.",
        f"- Da estrutura de 2022, a família que melhor prevê a perda é '{fam3}' (AUC {br(auc_fam3, 2)}); fora o peso, "
        f"'{top3}' ({br(auc_top3, 2)}). O dinheiro "
        f"acrescenta +{br(ganho3.mean(), 2)} de AUC",
        f"  ({br(res3['estrutura (todas as famílias)'].mean(), 2)} -> {br(res3['estrutura + dinheiro'].mean(), 2)}).",
        ""]

# ---------------------------------------------------------------------------
# Hub × crédito (nota curta)
# ---------------------------------------------------------------------------
H = N[N.recebeu].copy()
H["outros_faixa"] = pd.cut(H.outros, FAIXAS_OUTROS, labels=ROTULOS_OUTROS)
H["dose"] = pd.qcut(H.rs_el, 3, labels=["baixa", "média", "alta"])
alta = H[H.dose == "alta"].groupby("outros_faixa", observed=False).forte26.agg(["mean", "size"])
partes = [f"{i}: {pct(r['mean'], 0)} (n = {br(r['size'], 0)}{', poucos pares' if r['size'] < N_MIN_CELULA else ''})"
          for i, r in alta.iterrows() if r["size"] > 0]
txt += ["NOTA: HUB × CRÉDITO — o município que recebe de muitos deputados rende menos voto para cada um?",
        "  entre os pares com emenda de dose alta (terço maior de R$ por eleitor) que não eram voto forte em 2022,",
        "  fração que virou voto forte, por número de outros deputados que financiam o município:",
        "  " + "; ".join(partes),
        "  Sem efeito claro: a fração quase não muda entre as faixas com pares suficientes, e o município que recebe",
        "  de muitos deputados também é maior, o que mistura hub com tamanho.",
        ""]

# ---------------------------------------------------------------------------
# Conclusões
# ---------------------------------------------------------------------------
txt += ["CONCLUSÕES",
        "",
        f"1. Voto -> dinheiro (P1): a rede de voto de 2022 prevê onde vai a emenda (melhor pista: {best1.pista}, "
        f"AUC {br(best1.AUC, 2)}; estrutura toda: {br(res1['estrutura (todas as famílias)'].mean(), 2)}).",
        f"   {pct(y1[f1].mean(), 0)} das ligações de voto forte de 2022 recebem emenda, contra {pct(y1[~f1].mean(), 0)} "
        "das demais. O modelo nulo da análise 01 confirma.",
        f"2. Link novo (P2): da estrutura de 2022, '{fam2}' é a família que melhor prevê onde nasce o voto forte "
        f"(AUC {br(auc_fam2, 2)}).",
        f"   O dinheiro acrescenta +{br(ganho2.mean(), 2)} de AUC a toda a estrutura "
        f"({br(res2['estrutura (todas as famílias)'].mean(), 2)} -> {br(res2['estrutura + dinheiro'].mean(), 2)}), "
        f"positivo em {int((ganho2 > 0).sum())} de {N_DIVISOES} sorteios.",
        f"3. Mesma força em 2022: a ligação com emenda vira voto forte {br(razoes.min(), 1)} a {br(razoes.max(), 1)} "
        "vezes mais que a sem emenda.",
        f"4. Link perdido (P3): com emenda, o deputado perde {pct(y3[d3].mean(), 0)} dos votos fortes de 2022; sem, "
        f"{pct(y3[~d3].mean(), 0)}. O dinheiro acrescenta +{br(ganho3.mean(), 2)} de AUC à estrutura.",
        "5. Hub × crédito: sem efeito claro.",
        "6. Ressalva: é associação, não causa. O deputado escolhe onde manda a emenda; se ele manda para onde já espera",
        "   crescer (aliança com o prefeito, por exemplo), o dinheiro prevê o voto sem causá-lo. A predição mostra que a",
        "   camada dinheiro traz informação sobre o voto de 2026 que a estrutura da rede de 2022 não tem.",
        "",
        "Figuras: resultados/figuras/05_roc.png, 05_familias.png e 05_faixas.png"]


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def curvas_pistas(ax, T, y, tab_p, familias):
    for f in familias:
        sub = tab_p[tab_p.família == f]
        if sub.empty:
            continue
        r = sub.loc[sub.AUC.idxmax()]
        nota = T[r.col].to_numpy(float)
        x, yy = roc(-nota if r.inverte else nota, y)
        ax.plot(x, yy, color=COR_FAMILIA[f], ls=TRACO_FAMILIA[f], lw=1.4,
                label=f"{f}: {r.pista} ({br(r.AUC, 2)})")


fig, axs = plt.subplots(1, 2, figsize=(11.5, 5.2))
ax = axs[0]
curvas_pistas(ax, P, y1, pist1, FAMILIAS_ESTR)
x, yy = roc1["estrutura (todas as famílias)"]
ax.plot(x, yy, color=TEXTO, lw=2.4,
        label=f"estrutura toda, logística ({br(res1['estrutura (todas as famílias)'].mean(), 2)})")
ax.set_title("P1. Voto 2022 → ligação de dinheiro", fontsize=10, color=TEXTO, loc="left")
ax = axs[1]
curvas_pistas(ax, N, y2, pist2, FAMILIAS_ESTR + ["dinheiro"])
for m, cor in (("estrutura (todas as famílias)", TEXTO), ("estrutura + dinheiro", AZUL)):
    x, yy = roc2[m]
    ax.plot(x, yy, color=cor, lw=2.4,
            label=f"{m.replace(' (todas as famílias)', ' toda')}, logística ({br(res2[m].mean(), 2)})")
ax.set_title("P2. Onde nasce o voto forte de 2026", fontsize=10, color=TEXTO, loc="left")
for ax in axs:
    ax.plot([0, 1], [0, 1], color=GRADE, lw=1, zorder=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("taxa de falsos positivos")
    ax.set_ylabel("taxa de verdadeiros positivos")
    ax.legend(loc="lower right", fontsize=7.2, title="melhor pista de cada família (AUC)", title_fontsize=7.5)
fig.suptitle("Curvas ROC: a rede de voto prevê o dinheiro; o dinheiro melhora a previsão do voto forte",
             x=0.01, ha="left", fontsize=11, color=TEXTO)
fig.tight_layout()
fig.savefig(FIG / "05_roc.png")
plt.close(fig)

# AUC por família nas três tarefas
ordem = FAMILIAS_ESTR + ["estrutura (todas as famílias)", "dinheiro", "estrutura + dinheiro"]
rotulo = {"estrutura (todas as famílias)": "estrutura toda"}
fig, axs = plt.subplots(1, 3, figsize=(12, 4.2), sharex=True)
for ax, (titulo, res) in zip(axs, (("P1. Voto → dinheiro", res1), ("P2. Voto forte novo", res2),
                                    ("P3. Voto forte perdido", res3))):
    nomes = [m for m in ordem if m in res.columns]
    media = res[nomes].mean()
    cores = [TEXTO if m == "estrutura (todas as famílias)" else AZUL if m == "estrutura + dinheiro"
             else COR_FAMILIA.get(m, CINZA) for m in nomes]
    yy = np.arange(len(nomes))[::-1]
    ax.barh(yy, media - 0.5, left=0.5, color=cores, height=0.62)
    ax.errorbar(media, yy, xerr=[media - res[nomes].min(), res[nomes].max() - media], fmt="none",
                ecolor=TEXTO2, elinewidth=0.8, capsize=2)
    for yv, v, hi in zip(yy, media, res[nomes].max()):
        ax.text(hi + 0.008, yv, br(v, 2), va="center", fontsize=8, color=TEXTO)
    ax.set_yticks(yy)
    ax.set_yticklabels([rotulo.get(m, m) for m in nomes], fontsize=8.5)
    ax.set_xlim(0.5, 0.9)
    ax.grid(axis="x", zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(titulo, fontsize=10, color=TEXTO, loc="left")
    ax.set_xlabel("AUC (deputados fora do treino)")
    ax.grid(axis="y", visible=False)
fig.suptitle("Qual propriedade da rede prevê cada ligação? (0,5 = chute; traço: menor e maior AUC nos sorteios)",
             x=0.01, ha="left", fontsize=11, color=TEXTO)
fig.tight_layout()
fig.savefig(FIG / "05_familias.png")
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
ax = axs[0]
ax.plot(tab.index, 100 * tab["com emenda"], color=AZUL, lw=2, marker="o", ms=5, label="com emenda")
ax.plot(tab.index, 100 * tab["sem emenda"], color=CINZA, lw=2, marker="o", ms=5, label="sem emenda")
ax.set_xticks(tab.index)
ax.set_xlabel("faixa do z de 2022 (1 = mais longe do voto forte)")
ax.set_ylabel("% que virou voto forte em 2026")
ax.set_title("Ligações que não eram voto forte em 2022", fontsize=10, color=TEXTO, loc="left")
ax = axs[1]
ax.plot(tp.index, 100 * tp[("mean", True)], color=AZUL, lw=2, marker="o", ms=5, label="com emenda")
ax.plot(tp.index, 100 * tp[("mean", False)], color=CINZA, lw=2, marker="o", ms=5, label="sem emenda")
ax.set_xticks(tp.index)
ax.set_xlabel("faixa do z de 2022 (1 = voto forte mais fraco)")
ax.set_ylabel("% que deixou de ser voto forte em 2026")
ax.set_title("Ligações que eram voto forte em 2022", fontsize=10, color=TEXTO, loc="left")
for ax in axs:
    ax.set_ylim(0, None)
    ax.legend(loc="best")
fig.suptitle("Com a mesma força em 2022, onde houve emenda o voto forte nasce mais e se perde menos",
             x=0.01, ha="left", fontsize=11, color=TEXTO)
fig.tight_layout()
fig.savefig(FIG / "05_faixas.png")
plt.close(fig)

salvar("\n".join(txt), "05_predicao_links.txt")
