"""Disputa dentro da cidade: quando vários deputados mandam emenda para o mesmo município, quem ganha voto?

Rede: camada dinheiro do painel (base.py), dentro da UF. Olhamos cada município com 2 ou mais deputados do painel
que mandaram emenda e os deputados ligados a ele.

  peso relativo da ligação  R$ do deputado no município ÷ R$ que o município recebeu de todos os deputados do
                            painel (peso da aresta dividido pela força do município)
  maior financiador         o deputado com o maior peso relativo no município (empate: todos os empatados contam
                            como maior financiador)
  ganho                     s26 − s22: mudança da fatia do deputado no município, em pontos percentuais
  virou voto forte          entre os pares que não eram voto forte em 2022, ser voto forte em 2026 (voto_forte.py)

Perguntas:
  1  O maior financiador ganha mais que os demais? Em geral e com a mesma força em 2022 (quintil da fatia 2022).
  2  É por mandar mais que os rivais ou por mandar muito? Comparação dentro do mesmo terço de R$ por eleitor.
  3  O mesmo deputado ganha mais nas cidades em que é o maior financiador do que nas outras em que também mandou
     emenda? (controla tudo que é do deputado)
  4  O efeito muda com o número de financiadores do município?
  5  Medida contínua: correlação de Spearman, dentro de cada município, entre peso relativo e ganho.

Intervalos: bootstrap por deputado (reamostra deputados inteiros, como a análise 02).
Isto é associação, não causa: o deputado mais ligado ao município pode mandar mais dinheiro e ganhar mais voto pelo
mesmo motivo (aliança com o prefeito, por exemplo).

Uso:  python3 analises/07_disputa_cidade.py     (~10 s)
Saídas: resultados/07_disputa_cidade.txt e resultados/figuras/07_disputa.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

from base import RESULTADOS, painel, salvar

# ---------------------------------------------------------------------------
# Parâmetros (todas as escolhas arbitrárias ficam aqui)
# ---------------------------------------------------------------------------
SEMENTE = 2026
N_BOOT = 1000                   # reamostragens de deputados para o IC 95%
MIN_FINANCIADORES = 2           # municípios com pelo menos tantos deputados do painel mandando emenda
N_FAIXAS_FORCA = 5              # quintis da fatia 2022 (mesma força prévia)
N_FAIXAS_DOSE = 3               # terços de R$ por eleitor
FAIXAS_DISPUTA = [1, 2, 5, np.inf]          # nº de financiadores do município: 2 / 3 a 5 / 6 ou mais
ROTULOS_DISPUTA = ["2 financiadores", "3 a 5", "6 ou mais"]
MIN_FIN_SPEARMAN = 3            # Spearman só em municípios com pelo menos 3 financiadores (com 2 dá sempre ±1)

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


def pp(x: float, casas: int = 2) -> str:
    """Pontos percentuais com sinal."""
    return ("+" if x >= 0 else "−") + br(abs(100 * x), casas)


# ---------------------------------------------------------------------------
# Dados
# ---------------------------------------------------------------------------
P = painel()
F = P[P.recebeu].copy()
F["n_fin"] = F.groupby("cd_ibge").id_camara.transform("size")
n_cidades_total = F.cd_ibge.nunique()
F = F[F.n_fin >= MIN_FINANCIADORES].reset_index(drop=True)
F["peso_rel"] = F.valor / F.groupby("cd_ibge").valor.transform("sum")
F["maior"] = F.peso_rel == F.groupby("cd_ibge").peso_rel.transform("max")
n_empates = int((F[F.maior].groupby("cd_ibge").size() > 1).sum())
F["forca"] = pd.qcut(F.s22.rank(method="first"), N_FAIXAS_FORCA, labels=False)
F["dose"] = pd.qcut(F.reais_por_eleitor.rank(method="first"), N_FAIXAS_DOSE, labels=False)
lim_dose = F.groupby("dose").reais_por_eleitor.max().round(0).tolist()
F["disputa"] = pd.cut(F.n_fin, FAIXAS_DISPUTA, labels=False)
F["novo"] = F.forte26 & ~F.forte22           # só faz sentido entre os que não eram voto forte em 2022
F["dep"] = pd.factorize(F.id_camara, sort=True)[0]
n_dep = F.dep.max() + 1

# bootstrap: matriz de pesos (quantas vezes cada deputado entra em cada reamostragem)
sorteio = rng.integers(0, n_dep, size=(N_BOOT, n_dep))
W = np.zeros((N_BOOT, n_dep))
np.add.at(W, (np.repeat(np.arange(N_BOOT), n_dep), sorteio.ravel()), 1)


def diferenca(df: pd.DataFrame, y: str, celula: np.ndarray | None = None) -> dict:
    """Diferença média (maior financiador − demais) de y, dentro de células, ponderada pelo nº de maiores.

    Sem célula: diferença simples das médias. IC 95% por bootstrap de deputados.
    """
    cel = np.zeros(len(df), int) if celula is None else pd.factorize(celula, sort=True)[0]
    n_cel = cel.max() + 1
    chave = cel * 2 + df.maior.to_numpy().astype(int)
    S = np.zeros((n_dep, 2 * n_cel))
    C = np.zeros((n_dep, 2 * n_cel))
    np.add.at(S, (df.dep.to_numpy(), chave), df[y].to_numpy().astype(float))
    np.add.at(C, (df.dep.to_numpy(), chave), 1)

    def est(s, c):
        ct, cd = c[..., 1::2], c[..., 0::2]
        ok = (ct > 0) & (cd > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            dif = np.where(ok, s[..., 1::2] / np.where(ok, ct, 1) - s[..., 0::2] / np.where(ok, cd, 1), 0)
        w = np.where(ok, ct, 0)
        return (w * dif).sum(-1) / w.sum(-1)

    e = est(S.sum(0), C.sum(0))
    boot = est(W @ S, W @ C)
    ok = (C.sum(0)[1::2] > 0) & (C.sum(0)[0::2] > 0)
    n_maior = int(C.sum(0)[1::2][ok].sum())
    n_demais = int(C.sum(0)[0::2][ok].sum())
    deps = int(((C[:, 1::2] > 0) & ok).any(1).sum()) if celula is not None else int(n_dep)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(dif=e, lo=lo, hi=hi, n_maior=n_maior, n_demais=n_demais, deps=deps)


def linha(rot: str, r: dict, largura: int = 34) -> str:
    return (f"  {rot:<{largura}} {pp(r['dif'])} p.p.  [{pp(r['lo'])}, {pp(r['hi'])}]   "
            f"n = {br(r['n_maior'], 0)} maiores / {br(r['n_demais'], 0)} demais")


nv = F[~F.forte22]   # pares que podiam virar voto forte

txt = ["DISPUTA DENTRO DA CIDADE — quem ganha voto quando vários deputados mandam emenda para o mesmo município?",
       "",
       f"municípios com emenda de deputados do painel: {br(n_cidades_total, 0)}; com {MIN_FINANCIADORES} ou mais "
       f"financiadores: {br(F.cd_ibge.nunique(), 0)}",
       f"pares deputado × município nesses municípios: {br(len(F), 0)} ({br(F.maior.sum(), 0)} maiores financiadores, "
       f"{br((~F.maior).sum(), 0)} demais; {n_empates} municípios com empate no maior)",
       f"deputados: {n_dep}",
       "ganho = mudança da fatia do deputado no município de 2022 para 2026, em pontos percentuais (p.p.)",
       f"IC 95% por bootstrap de deputados ({N_BOOT} reamostragens)",
       ""]

# ---------------------------------------------------------------------------
# 1. Maior financiador × demais
# ---------------------------------------------------------------------------
r_bruto = diferenca(F, "delta")
r_forca = diferenca(F, "delta", F.forca.to_numpy())
r_novo = diferenca(nv, "novo", nv.forca.to_numpy())
por_forca = {q: diferenca(F[F.forca == q], "delta") for q in range(N_FAIXAS_FORCA)}
media = F.groupby("maior").delta.mean()
media_forca = F.groupby(["forca", "maior"]).delta.mean().unstack()
lim_forca = F.groupby("forca").s22.max().tolist()

txt += ["1. MAIOR FINANCIADOR × DEMAIS",
        f"  ganho médio: maior financiador {pp(media[True])} p.p.; demais {pp(media[False])} p.p.",
        "  diferença (maior − demais)",
        linha("sem controle", r_bruto),
        linha("mesma força em 2022 (quintil)", r_forca),
        linha("virou voto forte (mesma força)", r_novo),
        "",
        f"  {'por quintil da fatia 2022':<34}{'maior':>8}   {'demais':>8}   diferença [IC 95%]"]
for q in range(N_FAIXAS_FORCA):
    ini = 0 if q == 0 else lim_forca[q - 1]
    r = por_forca[q]
    rot = f"{q + 1}º ({br(100 * ini, 1)}% a {br(100 * lim_forca[q], 1)}%)"
    txt.append(f"  {rot:<34}{pp(media_forca.loc[q, True]):>8}   {pp(media_forca.loc[q, False]):>8}   "
               f"{pp(r['dif'])} [{pp(r['lo'])}, {pp(r['hi'])}]")
todos_q = all(por_forca[q]["lo"] > 0 for q in range(N_FAIXAS_FORCA))
cai_q = por_forca[0]["dif"] > por_forca[N_FAIXAS_FORCA - 1]["dif"]
txt += ["",
        "Leitura:",
        f"- Nos municípios disputados, o deputado que manda a maior parte do dinheiro ganha {pp(r_forca['dif'])} p.p.",
        "  de fatia a mais que os outros financiadores, comparando deputados com a mesma força em 2022.",
        f"- A diferença {'aparece nos ' + str(N_FAIXAS_FORCA) + ' quintis de força' if todos_q else 'não aparece em todos os quintis'}"
        f"{' e é maior onde o deputado era fraco em 2022' if cai_q else ''}.",
        f"- Entre as ligações que não eram voto forte em 2022, a do maior financiador vira voto forte {pp(r_novo['dif'], 1)}",
        "  p.p. mais vezes.",
        ""]

# ---------------------------------------------------------------------------
# 2. Mandar mais que os rivais × mandar muito
# ---------------------------------------------------------------------------
por_dose = {t: diferenca(F[F.dose == t], "delta", F.forca[F.dose == t].to_numpy()) for t in range(N_FAIXAS_DOSE)}
r_ajust = diferenca(F, "delta", (F.forca * N_FAIXAS_DOSE + F.dose).to_numpy())
media_dose = F.groupby(["dose", "maior"]).delta.mean().unstack()
rot_dose = [f"até R$ {br(lim_dose[0], 0)}", f"R$ {br(lim_dose[0], 0)} a {br(lim_dose[1], 0)}",
            f"acima de R$ {br(lim_dose[1], 0)}"]
txt += ["2. MANDAR MAIS QUE OS RIVAIS OU MANDAR MUITO?",
        f"  {'terço de R$ por eleitor (dose)':<34}{'maior':>8}   {'demais':>8}   diferença com a mesma força [IC 95%]"]
for t in range(N_FAIXAS_DOSE):
    r = por_dose[t]
    txt.append(f"  {rot_dose[t]:<34}{pp(media_dose.loc[t, True]):>8}   {pp(media_dose.loc[t, False]):>8}   "
               f"{pp(r['dif'])} [{pp(r['lo'])}, {pp(r['hi'])}]")
sig_dose = [por_dose[t]["lo"] > 0 for t in range(N_FAIXAS_DOSE)]
txt += [linha("mesma força e mesma dose", r_ajust),
        "",
        "Leitura:",
        f"- Com a mesma força em 2022 e o mesmo R$ por eleitor, o principal financiador ainda ganha {pp(r_ajust['dif'])} p.p.",
        "  a mais: conta mandar mais que os rivais, e não só o valor.",
        f"- Mas a vantagem depende do valor: na dose alta ela é {pp(por_dose[N_FAIXAS_DOSE - 1]['dif'])} p.p.; na dose baixa,",
        f"  {pp(por_dose[0]['dif'])} p.p.{' (não se distingue de zero)' if not sig_dose[0] else ''}.",
        "  Ser o principal financiador com pouco dinheiro por eleitor quase não faz diferença.",
        ""]

# ---------------------------------------------------------------------------
# 3. Mesmo deputado
# ---------------------------------------------------------------------------
r_mesmo = diferenca(F, "delta", (F.dep * N_FAIXAS_FORCA + F.forca).to_numpy())
r_mesmo_novo = diferenca(nv, "novo", (nv.dep * N_FAIXAS_FORCA + nv.forca).to_numpy())
tipos = F.groupby("dep").maior.agg(["any", "all"])
n_dep_ambos = int((tipos["any"] & ~tipos["all"]).sum())
txt += ["3. MESMO DEPUTADO: CIDADES ONDE É O MAIOR FINANCIADOR × CIDADES ONDE NÃO É",
        f"  deputados que são maior financiador em algumas cidades e não em outras: {n_dep_ambos}",
        linha("ganho (mesmo deputado e força)", r_mesmo),
        linha("virou voto forte (idem)", r_mesmo_novo),
        f"  deputados com as duas situações no mesmo quintil de força: {r_mesmo['deps']}",
        "",
        "Leitura:",
        f"- O mesmo deputado ganha {pp(r_mesmo['dif'])} p.p. a mais nas cidades onde é o principal financiador do que nas",
        "  cidades de mesma força em que também mandou emenda, mas outro mandou mais. Isso tira o que é do deputado",
        "  (partido, popularidade, ter crescido no estado todo).",
        ""]

# ---------------------------------------------------------------------------
# 4. Tamanho da disputa
# ---------------------------------------------------------------------------
por_disp = {k: diferenca(F[F.disputa == k], "delta", F.forca[F.disputa == k].to_numpy())
            for k in range(len(ROTULOS_DISPUTA))}
n_cid_disp = F.groupby("disputa").cd_ibge.nunique()
txt += ["4. TAMANHO DA DISPUTA (nº de deputados do painel que mandam emenda ao município)",
        "  diferença maior − demais, com a mesma força em 2022"]
for k, rot in enumerate(ROTULOS_DISPUTA):
    txt.append(linha(f"{rot} ({br(n_cid_disp[k], 0)} municípios)", por_disp[k]))
difs_disp = [por_disp[k]["dif"] for k in range(len(ROTULOS_DISPUTA))]
cai_disp = all(a > b for a, b in zip(difs_disp, difs_disp[1:]))
txt += ["",
        "Leitura:",
        f"- A vantagem do principal financiador existe com poucos e com muitos rivais"
        f"{', mas diminui quando a disputa cresce' if cai_disp else ''}:",
        f"  {pp(difs_disp[0])} p.p. com 2 financiadores e {pp(difs_disp[-1])} p.p. com 6 ou mais.",
        ""]

# ---------------------------------------------------------------------------
# 5. Medida contínua
# ---------------------------------------------------------------------------
G = F[F.n_fin >= MIN_FIN_SPEARMAN]
rho = G.groupby("cd_ibge").apply(
    lambda g: spearmanr(g.peso_rel, g.delta)[0] if g.delta.nunique() > 1 and g.peso_rel.nunique() > 1 else np.nan,
    include_groups=False).dropna()
pos = int((rho > 0).sum())
teste = binomtest(pos, len(rho), 0.5)
txt += ["5. MEDIDA CONTÍNUA: Spearman entre peso relativo e ganho, dentro de cada município",
        f"  municípios com {MIN_FIN_SPEARMAN} ou mais financiadores: {br(len(rho), 0)}",
        f"  mediana {br(rho.median(), 3)}; média {br(rho.mean(), 3)}; correlação positiva em {br(100 * pos / len(rho), 1)}%"
        f" dos municípios ({'p < 0,001' if teste.pvalue < 0.001 else 'p = ' + br(teste.pvalue, 3)} contra 50%)",
        "",
        "Leitura:",
        "- Dentro do município, quanto maior a parte do dinheiro que o deputado manda, maior tende a ser o ganho dele.",
        "  A relação é fraca município a município (há muitos outros fatores), mas aparece na maioria deles.",
        ""]

# ---------------------------------------------------------------------------
# Conclusões
# ---------------------------------------------------------------------------
txt += ["CONCLUSÕES",
        "",
        f"1. Nos municípios que recebem de vários deputados, o principal financiador ganha {pp(r_forca['dif'])} p.p. de fatia",
        f"   a mais que os outros financiadores com a mesma força em 2022 ([{pp(r_forca['lo'])}, {pp(r_forca['hi'])}]).",
        f"2. Não é só o valor: com a mesma dose de R$ por eleitor, a vantagem continua ({pp(r_ajust['dif'])} p.p.), mas ela",
        f"   se concentra na dose alta ({pp(por_dose[N_FAIXAS_DOSE - 1]['dif'])} p.p.; na dose baixa, {pp(por_dose[0]['dif'])} p.p.).",
        f"3. O mesmo deputado ganha {pp(r_mesmo['dif'])} p.p. a mais onde é o principal financiador do que onde outro manda mais.",
        (f"4. A vantagem diminui quando a disputa cresce: {pp(difs_disp[0])} p.p. com 2 financiadores, {pp(difs_disp[-1])} p.p."
         " com 6 ou mais.") if cai_disp else "4. A vantagem existe com poucos e com muitos rivais.",
        "5. Ressalva: é associação, não causa. O deputado mais ligado ao município (ao prefeito, por exemplo) pode mandar",
        "   mais dinheiro e ganhar mais voto pelo mesmo motivo.",
        "",
        "Figura: resultados/figuras/07_disputa.png"]

salvar("\n".join(txt), "07_disputa_cidade.txt")

# ---------------------------------------------------------------------------
# Figura
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
ax = axes[0]
x = np.arange(1, N_FAIXAS_FORCA + 1)
ax.plot(x, 100 * media_forca[True].to_numpy(), color=AZUL, lw=2, marker="o", ms=5, label="maior financiador")
ax.plot(x, 100 * media_forca[False].to_numpy(), color=CINZA, lw=2, marker="o", ms=5, label="demais financiadores")
ax.axhline(0, color=TEXTO2, lw=0.8)
ax.set_xticks(x)
ax.set_xlabel("quintil da fatia do deputado no município em 2022 (1 = mais fraco)")
ax.set_ylabel("ganho médio de fatia 2022 → 2026 (p.p.)")
ax.set_title("Por força em 2022", loc="left", fontsize=10.5)
ax.legend(loc="upper right")

ax = axes[1]
x = np.arange(N_FAIXAS_DOSE)
ax.plot(x, 100 * media_dose[True].to_numpy(), color=AZUL, lw=2, marker="o", ms=5, label="maior financiador")
ax.plot(x, 100 * media_dose[False].to_numpy(), color=CINZA, lw=2, marker="o", ms=5, label="demais financiadores")
ax.axhline(0, color=TEXTO2, lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels(rot_dose)
ax.set_xlabel("R$ por eleitor que o deputado mandou ao município (terços)")
ax.set_title("Por dose", loc="left", fontsize=10.5)

fig.suptitle("Nos municípios com vários financiadores, quem manda a maior parte do dinheiro ganha mais voto",
             x=0.01, ha="left", fontsize=12, color=TEXTO)
fig.tight_layout()
fig.savefig(FIG / "07_disputa.png")
