# Análises

Tudo aqui parte de `dados/processados/` e não precisa baixar nada.

```bash
python3 analises/01_dinheiro_segue_voto.py   # hipótese B (voto → emenda), ~2 min
python3 analises/02_emenda_vira_voto.py      # hipótese A (emenda → voto), ~2 s
```

Os relatórios vão para `analises/resultados/`.

## `base.py`: o que toda análise usa

| função | o que faz |
|---|---|
| `carregar()` | as cinco tabelas de `dados/processados/` com os ids como texto |
| `painel()` | uma linha por par **deputado × município da UF dele**, com ou sem aresta (ver abaixo) |
| `indice_reduto()` | quociente locacional do voto (ver abaixo) |
| `backbone_disparidade()` | filtro de disparidade (Serrano et al., 2009) para rede bipartida ponderada |
| `curveball()` | modelo nulo: sorteia uma rede bipartida com os mesmos graus nos dois lados (Strona et al., 2014) |

### O painel

- **Deputados:** os 416 que mandaram emenda municipal e disputaram deputado federal em 2022 e em 2026 pela mesma UF.
- **Municípios:** todos os da UF do deputado, mesmo os que não receberam nada dele. São esses que servem de comparação.
- **Fora do painel:**
  - o AP, que não tem voto de 2026 no TSE;
  - o DF, que tem um município só e cujo dinheiro "municipal" vai para outros estados;
  - o dinheiro mandado para fora da UF do deputado (0,53% do valor).
- **Tamanho:** 150 mil pares, dos quais 27 mil receberam emenda.

### Índice de reduto

A camada voto é quase completa, porque todo deputado tem algum voto em quase todo município do estado. Grau e
densidade dessa camada não dizem nada. O que distingue os municípios é **onde o deputado vai acima da própria média**:

```
índice de reduto = fatia do deputado no município ÷ fatia do deputado no estado
```

- 1 significa que ele vai ali como vai no estado todo.
- **Reduto** é um índice de pelo menos 2 (`LIMIAR_REDUTO` em `base.py`). Com esse corte, 11,5% dos pares são reduto em 2022.

### Backbone

Para projeções (deputado–deputado, município–município) e para detecção de comunidades, a camada dinheiro densa
demais esconde a estrutura. Com `alfa = 0,05` o filtro de disparidade mantém 2.807 das 32.786 arestas.

### Modelo nulo

O curveball embaralha quem financia quem **dentro de cada UF** e preserva duas coisas:

- quantos municípios cada deputado financia;
- de quantos deputados cada município recebe.

Ele responde à pergunta "isso aconteceria só por causa dos graus?". Por exemplo, municípios grandes recebem de
muitos deputados e por isso tendem a coincidir com tudo.

## Primeiros resultados

### Hipótese B: o dinheiro segue o voto (`01`)

- **Contra o modelo nulo:** 34,8% das arestas de dinheiro caem em reduto 2022 do próprio deputado, contra 14,1% no nulo.
  A razão é 2,5 e o z passa de 100.
- **Por deputado:** 72% dos deputados ficam acima do próprio nulo (p < 0,05), e nenhum fica significativamente abaixo.
- **Por UF:** o efeito é mais forte em MG (4,3×), BA (3,7×) e PB (3,0×). É quase nulo em AC, RR, RO e ES, estados com
  poucos municípios.

### Hipótese A: onde mandou emenda, ganhou voto (`02`)

O método compara o mesmo deputado, em municípios de tamanho e força em 2022 parecidos, com e sem emenda:

- **Efeito médio:** **+2,25 p.p.** de fatia da cidade (IC 95% de +1,97 a +2,54). A comparação ingênua dá só +0,9 p.p.,
  porque a regressão à média nos redutos esconde o efeito.
- **Dose:**

  | R$ por eleitor | Efeito |
  |---|---|
  | até R$ 28 | +0,4 p.p. |
  | R$ 28 a R$ 90 | +1,3 p.p. |
  | acima de R$ 90 | +5,3 p.p. |

- **Forma:** emenda Pix rende mais que emenda com finalidade (+2,8 contra +2,0 p.p.).
- **Momento:** o dinheiro pago no ano da eleição rende mais. Onde nada foi pago em 2026, o efeito cai para +0,9 p.p.

**Atenção: isto não é efeito causal.** O desenho controla tudo que é do deputado, a regressão à média e o tamanho do
município. Ele **não** controla a causalidade reversa: o deputado pode mandar dinheiro para onde já sente que está
crescendo, por aliança com o prefeito, por exemplo. O resultado é uma associação condicionada.

## Próximos passos sugeridos

- **Placebo:** a emenda do deputado X mexe no voto de *outros* deputados no mesmo município? Se mexer em todo mundo,
  o efeito é do município (prefeito, ciclo local) e não da emenda.
- **Prefeito aliado:** cruzar com o partido do prefeito eleito em 2024 (TSE) para separar o efeito da emenda do
  efeito da aliança local.
- **Estrutura:** distribuição de grau e de força, hubs e perfil "concentrador × espalhador" (HHI por deputado).
- **Projeção deputado–deputado no backbone:** comunidades (Louvain/Leiden) comparadas com partido e federação (NMI) e
  com a geografia.
- **Municípios disputados:** número de deputados que financiam × número efetivo de candidatos (1/Σs²).
- **Previsão de link:** prever os redutos de 2026 só com 2022, só com dinheiro e com os dois, medindo o ganho em AUC.
