"""Hipótese A (emenda → voto): onde o deputado mandou emenda, ele ganhou mais fatia de 2022 para 2026?

Comparação: o mesmo deputado, em municípios de tamanho parecido onde ele tinha força parecida em
2022, com e sem emenda. Estrato = deputado × decil da fatia de 2022 dentro dos municípios dele ×
terço de tamanho do município na UF (municípios pequenos têm fatia mais volátil e recebem mais
R$ por eleitor; controlar o tamanho muda pouco o resultado, mas evita essa confusão). Dentro de cada
estrato compara o ganho médio (delta = s26 - s22) de quem recebeu com o de quem não recebeu, e
tira a média ponderada pelo número de municípios que receberam (ATT, efeito médio nos tratados).

Isso controla (a) tudo que é do deputado (ganhou ou perdeu no estado inteiro, mudou de partido...)
e (b) a regressão à média (quem estava muito alto em 2022 tende a cair). NÃO controla a causalidade
reversa: o deputado pode mandar dinheiro justamente para onde está crescendo. Por isso o resultado
é "associação condicionada", não efeito causal.

Intervalos: bootstrap por deputado (reamostra deputados inteiros), 1.000 repetições.

Uso:  python3 analises/02_emenda_vira_voto.py
Saída: resultados/02_emenda_vira_voto.txt
"""
import numpy as np
import pandas as pd

from base import painel, salvar

N_BOOT = 1000
N_FAIXAS = 10
rng = np.random.default_rng(2026)

P = painel()
faixa_s22 = P.groupby("id_camara").s22.transform(lambda s: pd.qcut(s.rank(method="first"), N_FAIXAS, labels=False))
terco_tamanho = P.groupby("uf").tamanho.transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
P["estrato"] = P.id_camara + "_" + faixa_s22.astype(str) + "_" + terco_tamanho.astype(str)
P["delta_lq"] = P.lq26 - P.lq22
controle = ~P.recebeu


def att(tratado: pd.Series, y: str = "delta") -> tuple[float, float, float, int]:
    """ATT com IC 95% por bootstrap de deputados. `tratado` é uma máscara dentro de P.recebeu."""
    t = P[tratado].groupby("estrato").agg(dep=("id_camara", "first"), m=(y, "mean"), n=(y, "size"))
    c = P[controle].groupby("estrato")[y].mean().rename("mc")
    j = t.join(c, how="inner")
    j["num"] = (j.m - j.mc) * j.n
    por_dep = j.groupby("dep")[["num", "n"]].sum()
    est = por_dep.num.sum() / por_dep.n.sum()
    idx = rng.integers(0, len(por_dep), size=(N_BOOT, len(por_dep)))
    boot = por_dep.num.to_numpy()[idx].sum(1) / por_dep.n.to_numpy()[idx].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return est, lo, hi, int(por_dep.n.sum())


def linha(rotulo: str, tratado: pd.Series, y: str = "delta", escala: float = 100, unid: str = "p.p.") -> str:
    est, lo, hi, n = att(tratado, y)
    return f"   {rotulo:<38} {escala * est:+6.2f} {unid}  [{escala * lo:+.2f}, {escala * hi:+.2f}]   n={n:,}"


tr = P.recebeu
faixas_lq = pd.cut(P.lq22, [-np.inf, 0.5, 1, 2, 4, np.inf], labels=["< 0,5", "0,5–1", "1–2", "2–4", ">= 4"])
dose = pd.qcut(P.reais_por_eleitor.where(tr), 3, labels=["baixo", "médio", "alto"])
limites_dose = P.reais_por_eleitor[tr].quantile([1 / 3, 2 / 3]).round(0).tolist()
pix = P.valor_pix / P.valor.where(tr)
em_2026 = P.valor_pago_2026 / P.valor.where(tr)

linhas = [
    "HIPÓTESE A — onde mandou emenda, o deputado ganhou mais voto de 2022 para 2026?",
    f"painel: {P.id_camara.nunique()} deputados, {len(P):,} pares; {tr.sum():,} pares com emenda",
    f"estrato = deputado × decil da fatia 2022 × terço de tamanho do município; ATT em pontos percentuais de fatia da cidade; IC 95% bootstrap por deputado",
    "",
    "0. Comparação ingênua (sem estrato)",
    f"   ganho médio com emenda:  {100 * P.delta[tr].mean():+.2f} p.p.",
    f"   ganho médio sem emenda:  {100 * P.delta[~tr].mean():+.2f} p.p.",
    "",
    "1. Efeito médio (ATT)",
    linha("todas as emendas", tr),
    linha("sensibilidade: índice de reduto", tr, "delta_lq", 1, "lq  "),
    "",
    "2. Por força em 2022 (índice de reduto 2022)",
    *[linha(f"lq22 {f}", tr & (faixas_lq == f)) for f in faixas_lq.cat.categories],
    "",
    f"3. Dose: R$ por eleitor (terços: até R$ {limites_dose[0]:.0f}, até R$ {limites_dose[1]:.0f}, acima)",
    *[linha(f"dose {f}", tr & (dose == f)) for f in dose.cat.categories],
    "",
    "4. Forma de transferência (>= 50% do valor)",
    linha("mais emenda Pix", tr & (pix >= 0.5)),
    linha("mais com finalidade definida", tr & (pix < 0.5)),
    "",
    "5. Momento do pagamento",
    linha("> 50% pago em 2026 (ano da eleição)", tr & (em_2026 > 0.5)),
    linha("<= 50% pago em 2026", tr & (em_2026 <= 0.5)),
    linha("nada pago em 2026", tr & (em_2026 == 0)),
    "",
    "6. Resultado do deputado em 2026",
    *[linha(r.lower(), tr & (P.resultado_2026 == r)) for r in P.resultado_2026.value_counts().index
      if (tr & (P.resultado_2026 == r)).sum() >= 200],
]
salvar("\n".join(linhas), "02_emenda_vira_voto.txt")
