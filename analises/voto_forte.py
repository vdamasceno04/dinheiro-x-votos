"""Voto forte: ligação deputado–município com mais votos do que o acaso daria.

Acaso: cada eleitor do município vota no deputado com chance p = fatia do deputado no estado. Isso mantém o total
de votos de cada deputado e de cada município (modelo de configuração com pesos) e tira qualquer preferência local.

    esperado = n * p                 n = votos válidos para deputado federal no município
    desvio   = sqrt(n * p * (1 - p))
    z        = (votos - esperado) / desvio

Classe (as três da aula 3):
    favorável    chance de ter pelo menos esses votos por sorte <= 0,135%  -> voto forte
    rejeição     chance de ter no máximo esses votos por sorte <= 0,135%
    indiferente  o resto
0,135% é a chance de passar de 3 desvios numa curva normal. A chance é calculada exatamente (binomial), porque
onde o esperado é de poucos votos a curva não é normal e o z exagera.

Uso:
    from voto_forte import classificar
    c = classificar(pares, voto, mun, 2026)   # pares: id_camara, cd_ibge, uf, votos (0 se não teve voto)
"""
import numpy as np
import pandas as pd
from scipy.stats import binom, norm

CAUDA = norm.sf(3)  # 0,135%


def classificar(pares: pd.DataFrame, voto: pd.DataFrame, mun: pd.DataFrame, ano: int) -> pd.DataFrame:
    """Devolve, com o mesmo índice de `pares`: esperado, z e classe.

    pares  colunas id_camara, cd_ibge, uf (do município) e votos do deputado ali (0 se nenhum)
    voto   arestas_voto_<ano>.csv (dá o total do deputado e o estado em que concorreu)
    mun    municipios.csv
    Classe vazia quando não há como comparar: deputado sem voto no ano ou município fora do estado dele.
    """
    validos = f"votos_validos_{ano}"
    n_mun = mun.set_index("cd_ibge")[validos]
    n_uf = mun.groupby("uf")[validos].sum()
    dep = voto.groupby("id_camara").agg(total=("votos", "sum"), uf_voto=("uf", "first"))
    dep["p"] = dep.total / dep.uf_voto.map(n_uf)

    r = pares[["id_camara", "cd_ibge", "uf", "votos"]].join(dep[["p", "uf_voto"]], on="id_camara")
    r["n"] = r.cd_ibge.map(n_mun)
    ok = r.p.notna() & r.n.notna() & (r.uf == r.uf_voto)

    out = pd.DataFrame(index=r.index, data={"esperado": np.nan, "z": np.nan, "classe": ""})
    n, p, x = r.n[ok].astype(int), r.p[ok], r.votos[ok].astype(int)
    out.loc[ok, "esperado"] = n * p
    out.loc[ok, "z"] = (x - n * p) / np.sqrt(n * p * (1 - p))
    acima = binom.sf(x - 1, n, p)   # chance de ter pelo menos x votos ao acaso
    abaixo = binom.cdf(x, n, p)     # chance de ter no máximo x votos ao acaso
    out.loc[ok, "classe"] = np.select([acima <= CAUDA, abaixo <= CAUDA], ["favorável", "rejeição"], "indiferente")
    return out
