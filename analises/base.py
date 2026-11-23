"""Base comum das análises: carrega a rede, monta o painel deputado × município e traz as
ferramentas que quase toda análise usa (índice de reduto, backbone e modelo nulo).

Uso (os scripts em analises/ importam direto):
    from base import carregar, painel
    P = painel()          # um par deputado × município por linha, todos os municípios da UF do deputado

Ver analises/LEIA-ME.md para as definições.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
PROC = RAIZ / "dados" / "processados"
RESULTADOS = Path(__file__).resolve().parent / "resultados"

# UFs que ficam fora do painel, e por quê
UFS_FORA = {
    "AP": "sem votos de deputado federal no arquivo do TSE 2026",
    "DF": "um município só; o dinheiro 'municipal' dos deputados do DF vai para outros estados",
}

# Um município é reduto do deputado quando a fatia dele ali é pelo menos LIMIAR_REDUTO vezes a fatia no estado
LIMIAR_REDUTO = 2.0


# ---------------------------------------------------------------------------
# Carga
# ---------------------------------------------------------------------------
def carregar() -> dict[str, pd.DataFrame]:
    """As cinco tabelas de dados/processados/, com os ids lidos como texto."""
    ids = {"id_camara": str, "cd_ibge": str}
    return {
        "dep": pd.read_csv(PROC / "deputados.csv", dtype=str),
        "mun": pd.read_csv(PROC / "municipios.csv", dtype={"cd_ibge": str, "cd_tse": str}),
        "din": pd.read_csv(PROC / "arestas_dinheiro.csv", dtype=ids),
        "v22": pd.read_csv(PROC / "arestas_voto_2022.csv", dtype=ids),
        "v26": pd.read_csv(PROC / "arestas_voto_2026.csv", dtype=ids),
    }


# ---------------------------------------------------------------------------
# Índice de reduto
# ---------------------------------------------------------------------------
def indice_reduto(voto: pd.DataFrame, mun: pd.DataFrame, ano: int) -> pd.Series:
    """Quociente locacional: fatia do deputado no município ÷ fatia do deputado no estado.

    1 = o deputado vai ali como vai no estado todo; 3 = três vezes melhor que a média dele.
    Corrige o problema da camada voto ser quase completa: todo deputado tem algum voto em quase
    todo município do estado, então o que importa é onde ele vai acima da própria média.
    """
    validos = mun.set_index("cd_ibge")[f"votos_validos_{ano}"]
    validos_uf = mun.groupby("uf")[f"votos_validos_{ano}"].sum()
    votos_dep = voto.groupby("id_camara").votos.transform("sum")
    fatia_estado = votos_dep / voto.uf.map(validos_uf)
    fatia_mun = voto.votos / voto.cd_ibge.map(validos)
    return fatia_mun / fatia_estado


# ---------------------------------------------------------------------------
# Painel deputado × município
# ---------------------------------------------------------------------------
def deputados_do_painel(d: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Deputados que mandaram emenda e disputaram deputado federal em 2022 e 2026 pela mesma UF."""
    dep = d["dep"]
    ok = (
        (dep.cargo_2022 == "DEPUTADO FEDERAL")
        & (dep.cargo_2026 == "DEPUTADO FEDERAL")
        & (dep.uf_tse_2022 == dep.uf_tse_2026)
        & ~dep.uf_tse_2026.isin(UFS_FORA)
        & (dep.na_camada_dinheiro == "True")
        & (dep.na_camada_voto_2022 == "True")
        & (dep.na_camada_voto_2026 == "True")
    )
    cols = ["id_camara", "nome", "uf_tse_2026", "partido_2026", "federacao_2026", "resultado_2026"]
    return dep.loc[ok, cols].rename(columns={"uf_tse_2026": "uf"})


def painel(d: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Uma linha por par (deputado, município da UF dele), tenha ou não aresta.

    Colunas principais:
      valor, valor_pix, valor_finalidade, valor_pago_<ano>, n_emendas   camada dinheiro (0 = não mandou)
      recebeu            mandou pelo menos R$ 1 de emenda ao município
      s22, s26           fatia_cidade em 2022 e 2026 (0 = nenhum voto)
      lq22, lq26         índice de reduto (quociente locacional) em 2022 e 2026
      reduto22, reduto26 lq >= LIMIAR_REDUTO
      delta              s26 - s22 (ganho de fatia do deputado no município)
      tamanho            votos válidos para dep. federal no município em 2022 (aproximação da população)
      reais_por_eleitor  valor / tamanho
    """
    d = d or carregar()
    mun = d["mun"]
    deps = deputados_do_painel(d)

    pares = deps.merge(mun[["cd_ibge", "nome", "uf", "votos_validos_2022"]]
                       .rename(columns={"nome": "municipio", "votos_validos_2022": "tamanho"}), on="uf")

    din = d["din"][d["din"].mesma_uf]  # 0,53% do valor sai da UF do deputado: fica fora do painel
    cols_din = ["valor", "valor_pix", "valor_finalidade",
                "valor_pago_2024", "valor_pago_2025", "valor_pago_2026", "n_emendas"]
    pares = pares.merge(din[["id_camara", "cd_ibge", *cols_din]], on=["id_camara", "cd_ibge"], how="left")

    for ano in (2022, 2026):
        v = d[f"v{ano % 100}"].copy()
        v[f"lq{ano % 100}"] = indice_reduto(v, mun, ano)
        v = v.rename(columns={"fatia_cidade": f"s{ano % 100}"})
        pares = pares.merge(v[["id_camara", "cd_ibge", f"s{ano % 100}", f"lq{ano % 100}"]],
                            on=["id_camara", "cd_ibge"], how="left")

    pares[cols_din + ["s22", "s26", "lq22", "lq26"]] = pares[cols_din + ["s22", "s26", "lq22", "lq26"]].fillna(0)
    pares["recebeu"] = pares.valor > 0
    pares["reduto22"] = pares.lq22 >= LIMIAR_REDUTO
    pares["reduto26"] = pares.lq26 >= LIMIAR_REDUTO
    pares["delta"] = pares.s26 - pares.s22
    pares["reais_por_eleitor"] = pares.valor / pares.tamanho.replace(0, np.nan)
    return pares


# ---------------------------------------------------------------------------
# Backbone
# ---------------------------------------------------------------------------
def backbone_disparidade(arestas: pd.DataFrame, lado_a: str, lado_b: str, peso: str,
                         alfa: float = 0.05) -> pd.DataFrame:
    """Filtro de disparidade (Serrano, Boguñá e Vespignani, 2009) para rede bipartida ponderada.

    Para cada nó, testa se o peso da aresta é maior do que o esperado se a força do nó fosse
    dividida ao acaso entre as k arestas dele. Mantém a aresta se ela for significativa (p < alfa)
    para pelo menos uma das pontas. Devolve as arestas mantidas com as colunas p_<lado>.
    """
    a = arestas.copy()
    for lado in (lado_a, lado_b):
        g = a.groupby(lado)[peso]
        k = g.transform("size")
        fracao = a[peso] / g.transform("sum")
        # com uma aresta só (k=1) o teste não se aplica: p = 1 e quem decide é a outra ponta
        a[f"p_{lado}"] = np.where(k > 1, (1 - fracao) ** (k - 1), 1.0)
    return a[(a[f"p_{lado_a}"] < alfa) | (a[f"p_{lado_b}"] < alfa)]


# ---------------------------------------------------------------------------
# Modelo nulo
# ---------------------------------------------------------------------------
def curveball(linhas: list[set], rng: np.random.Generator, trocas_por_linha: int = 20) -> list[set]:
    """Sorteia uma rede bipartida com os mesmos graus da original nos dois lados (Strona et al., 2014).

    `linhas` é a lista de vizinhos de cada nó de um lado (ex.: municípios financiados por cada
    deputado). Cada troca pega dois nós, junta os vizinhos que só um deles tem e redistribui ao
    acaso, mantendo quantos cada um tinha. Assim o deputado continua financiando o mesmo número
    de municípios e cada município continua recebendo do mesmo número de deputados.
    """
    linhas = [set(x) for x in linhas]
    n = len(linhas)
    if n < 2:
        return linhas
    for _ in range(trocas_por_linha * n):
        i, j = rng.choice(n, 2, replace=False)
        so_i, so_j = linhas[i] - linhas[j], linhas[j] - linhas[i]
        if not so_i or not so_j:
            continue
        juntos = list(so_i | so_j)
        rng.shuffle(juntos)
        comum = linhas[i] & linhas[j]
        linhas[i] = comum | set(juntos[:len(so_i)])
        linhas[j] = comum | set(juntos[len(so_i):])
    return linhas


def salvar(texto: str, nome: str) -> None:
    """Imprime e grava o relatório em analises/resultados/<nome>."""
    print(texto)
    RESULTADOS.mkdir(exist_ok=True)
    (RESULTADOS / nome).write_text(texto + "\n", encoding="utf-8")
