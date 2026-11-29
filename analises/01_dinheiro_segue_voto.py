"""Hipótese B (voto → emenda): o deputado manda dinheiro para onde já era forte em 2022?

Medida: quantas arestas de dinheiro caem em municípios onde o próprio deputado tinha voto forte em 2022
(mais votos do que o acaso daria, acima de 3 desvios; ver voto_forte.py).
Modelo nulo: curveball dentro de cada UF, que mantém o número de municípios financiados por
cada deputado e o número de deputados que financiam cada município. Se o dinheiro cai em voto forte
muito mais que no nulo, a escolha do município segue o voto, e não só o tamanho ou a
"popularidade" do município entre os deputados.

Uso:  python3 analises/01_dinheiro_segue_voto.py [n_amostras]   (padrão 500, ~2 min)
Saídas: resultados/01_dinheiro_segue_voto.txt e resultados/01_por_deputado.csv
"""
import sys

import numpy as np
import pandas as pd

from base import RESULTADOS, curveball, painel, salvar

N_AMOSTRAS = int(sys.argv[1]) if len(sys.argv) > 1 else 500
rng = np.random.default_rng(2026)

P = painel()
fortes = set(zip(P.id_camara[P.forte22], P.cd_ibge[P.forte22]))

# --- observado ---------------------------------------------------------------
fin = P[P.recebeu]
por_dep = P.groupby("id_camara").agg(
    nome=("nome", "first"), uf=("uf", "first"), partido=("partido_2026", "first"),
    resultado=("resultado_2026", "first"),
    n_financiados=("recebeu", "sum"), n_fortes=("forte22", "sum"),
    n_ambos=("forte22", lambda s: (s & P.loc[s.index, "recebeu"]).sum()),
    valor=("valor", "sum"),
    valor_em_forte=("valor", lambda s: s[P.loc[s.index, "forte22"]].sum()),
)
por_dep["jaccard"] = por_dep.n_ambos / (por_dep.n_financiados + por_dep.n_fortes - por_dep.n_ambos)
por_dep["fatia_valor_em_forte"] = por_dep.valor_em_forte / por_dep.valor

# --- modelo nulo -------------------------------------------------------------
ufs = {uf: g.groupby("id_camara").cd_ibge.apply(set) for uf, g in fin.groupby("uf")}
nulo_total = np.empty(N_AMOSTRAS)
nulo_uf = {uf: np.empty(N_AMOSTRAS) for uf in ufs}
nulo_dep = {d: np.empty(N_AMOSTRAS) for d in por_dep.index}
for k in range(N_AMOSTRAS):
    total = 0
    for uf, viz in ufs.items():
        sorteio = curveball(viz.tolist(), rng)
        n_uf = 0
        for dep, muns in zip(viz.index, sorteio):
            n = sum((dep, m) in fortes for m in muns)
            nulo_dep[dep][k] = n
            n_uf += n
        nulo_uf[uf][k] = n_uf
        total += n_uf
    nulo_total[k] = total


def z(obs, amostras):
    dp = amostras.std()
    return (obs - amostras.mean()) / dp if dp > 0 else np.nan


obs_total = por_dep.n_ambos.sum()
n_arestas = len(fin)

por_dep["ambos_nulo"] = [nulo_dep[d].mean() for d in por_dep.index]
por_dep["z"] = [z(por_dep.n_ambos[d], nulo_dep[d]) for d in por_dep.index]
por_dep["p_acima"] = [(nulo_dep[d] >= por_dep.n_ambos[d]).mean() for d in por_dep.index]

tab_uf = pd.DataFrame({
    "arestas": fin.groupby("uf").size(),
    "em_forte_obs": [por_dep.n_ambos[por_dep.uf == uf].sum() for uf in ufs],
    "em_forte_nulo": [nulo_uf[uf].mean() for uf in ufs],
}, index=list(ufs))
tab_uf["razao"] = tab_uf.em_forte_obs / tab_uf.em_forte_nulo
tab_uf["z"] = [z(tab_uf.em_forte_obs[uf], nulo_uf[uf]) for uf in ufs]

# --- relatório ---------------------------------------------------------------
pct = lambda x: f"{100 * x:.1f}%"
linhas = [
    "HIPÓTESE B — o dinheiro segue o voto de 2022?",
    f"painel: {P.id_camara.nunique()} deputados, {P.uf.nunique()} UFs, {len(P):,} pares deputado × município da UF",
    "voto forte 2022 = mais votos do que o acaso daria, acima de 3 desvios (aula 3; ver voto_forte.py)",
    f"modelo nulo: curveball dentro de cada UF, {N_AMOSTRAS} amostras",
    "",
    "1. Fração de pares com voto forte em 2022",
    f"   entre os pares financiados:     {pct(P.forte22[P.recebeu].mean())}",
    f"   entre os pares não financiados: {pct(P.forte22[~P.recebeu].mean())}",
    f"   fatia do R$ que cai em voto forte: {pct(P.valor[P.forte22].sum() / P.valor.sum())}",
    "",
    "2. Arestas de dinheiro que caem em voto forte 2022 do próprio deputado",
    f"   observado: {obs_total:,} de {n_arestas:,} ({pct(obs_total / n_arestas)})",
    f"   nulo:      {nulo_total.mean():,.0f} ± {nulo_total.std():.0f} ({pct(nulo_total.mean() / n_arestas)})",
    f"   razão observado/nulo: {obs_total / nulo_total.mean():.2f}   z = {z(obs_total, nulo_total):.1f}"
    f"   (nenhuma amostra nula chegou ao observado: {(nulo_total >= obs_total).sum() == 0})",
    "",
    "3. Por deputado (sobreposição entre municípios financiados e municípios de voto forte 2022)",
    f"   Jaccard mediano: {por_dep.jaccard.median():.2f}   "
    f"fatia mediana do R$ em voto forte: {pct(por_dep.fatia_valor_em_forte.median())}",
    f"   deputados acima do nulo (p < 0,05): {(por_dep.p_acima < 0.05).sum()} de {len(por_dep)}"
    f" ({pct((por_dep.p_acima < 0.05).mean())})",
    f"   deputados abaixo do nulo (mandam para fora do voto forte, z < -2): {(por_dep.z < -2).sum()}",
    "",
    "4. Por UF",
    tab_uf.sort_values("razao", ascending=False).round(2).to_string(),
    "",
    "5. Deputados que menos seguem o próprio voto (menor z)",
    por_dep.sort_values("z")[["nome", "uf", "partido", "n_financiados", "n_fortes", "n_ambos", "ambos_nulo", "z"]]
    .head(10).round(1).to_string(),
]
salvar("\n".join(linhas), "01_dinheiro_segue_voto.txt")
por_dep.round(4).to_csv(RESULTADOS / "01_por_deputado.csv")
