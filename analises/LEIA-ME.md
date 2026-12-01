# Análises

Tudo aqui parte de `dados/processados/` e não precisa baixar nada.

```bash
python3 analises/01_dinheiro_segue_voto.py   # hipótese B (voto → emenda), ~4 min
python3 analises/02_emenda_vira_voto.py      # hipótese A (emenda → voto), ~2 s
python3 analises/03_estrutura.py             # propriedades da rede: graus, hubs, componentes, distâncias, ~1 min
python3 analises/04_partidos.py              # colegas de partido e de chapa andam juntos?, ~2 min
python3 analises/05_predicao_links.py        # predição de links: voto → dinheiro e dinheiro → voto forte, ~1 min
python3 analises/06_rede_no_tempo.py         # a rede do dinheiro em 2024, 2025 e 2026, ~5 min
python3 analises/07_disputa_cidade.py        # disputa dentro do município: quem manda mais ganha mais voto?, ~15 s
```

Os relatórios vão para `analises/resultados/` e as figuras para `analises/resultados/figuras/`.

## `base.py`: o que toda análise usa

| função | o que faz |
|---|---|
| `carregar()` | as cinco tabelas de `dados/processados/` com os ids como texto |
| `painel()` | uma linha por par **deputado × município da UF dele**, com ou sem aresta (ver abaixo) |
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

### Voto forte (`voto_forte.py`)

A camada voto é quase completa, porque todo deputado tem algum voto em quase todo município do estado. Grau e
densidade dessa camada não dizem nada. O que distingue os municípios é **onde o deputado tem mais voto do que o
acaso daria**:

- **Acaso:** cada eleitor do município vota no deputado com chance igual à fatia dele no estado. Isso mantém o total
  de votos de cada deputado e de cada município.
- **Classes (aula 3, exemplo do grafo de transição urbana):** favorável acima de 3 desvios do acaso, rejeição abaixo
  de 3 desvios, indiferente no meio. A chance é calculada exatamente (binomial): favorável é ter no máximo 0,135% de
  chance de tantos votos por sorte, o mesmo que 3 desvios numa curva normal.
- **Voto forte** é a classe favorável. No painel, 16,1% dos pares são voto forte em 2022 e 17,6% em 2026.
- O painel traz `z22`, `z26` (desvios em relação ao acaso), `classe22`, `classe26` e `forte22`, `forte26`.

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

- **Contra o modelo nulo:** 44,5% das arestas de dinheiro caem em município onde o próprio deputado tinha voto forte
  em 2022, contra 21,2% no nulo. A razão é 2,1 e o z passa de 100.
- **Valor:** 57,8% do R$ vai para municípios de voto forte do deputado.
- **Por deputado:** 75% dos deputados (310 de 416) ficam acima do próprio nulo (p < 0,05), e nenhum fica
  significativamente abaixo.
- **Por UF:** o efeito é mais forte em MG (3,6×), BA (3,2×) e PR (2,4×). É fraco em RR, RO, MS e AC, estados com
  poucos municípios.

### Hipótese A: onde mandou emenda, ganhou voto (`02`)

O método compara o mesmo deputado, em municípios de tamanho e força em 2022 parecidos, com e sem emenda:

- **Efeito médio:** **+2,25 p.p.** de fatia da cidade (IC 95% de +1,97 a +2,54). A comparação ingênua dá só +0,9 p.p.,
  porque a regressão à média nos municípios onde o deputado já era forte esconde o efeito.
- **Em voto forte:** onde houve emenda, a chance de a ligação ser voto forte sobe 23 p.p. a mais de 2022 para 2026.
- **Por classe em 2022:** o efeito é parecido onde a ligação era rejeição (+2,1), indiferente (+2,2) ou voto forte (+2,4).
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

### Estrutura da rede (`03`)

Comparação com o acaso: modelo G(N, L) da aula 3, sorteado **dentro de cada estado** (mesmos deputados, mesmos
municípios, mesmo número de ligações).

- **Tamanho:** o deputado típico financia 17,9% dos municípios do próprio estado e tem voto em 85,7% deles. A camada
  voto é quase completa; a estrutura dela está no peso, por isso a camada **voto forte** (16,6%).
- **Componentes:** as camadas de voto têm um componente por estado (candidato só recebe voto no estado). O dinheiro
  liga 19 estados num componente só com 123 ligações (0,5% do R$), de dois tipos:
  - DF → GO (72% desse valor): o DF não tem prefeitura e o dinheiro vai para o entorno;
  - outros estados → RS: 64 ligações de 38 deputados, 79% pagas em 2024, para Porto Alegre, São Leopoldo, Canoas,
    Lajeado e Eldorado do Sul. Coincide com as enchentes de maio de 2024.
- **Graus:** dividindo pelo grau médio do estado, o desvio do grau dos deputados é 0,46 na rede real e 0,13 no
  acaso. Espalhar ou concentrar a emenda é escolha do deputado: Luiz Carlos Motta (SP) financia 287 municípios;
  Adail Filho (AM), 4. Do lado dos municípios há hubs que o acaso não produz (49 deputados num município, contra
  23 no acaso). Não é lei de potência: os dois lados têm teto (municípios do estado, tamanho da bancada).
- **Forças:** o valor por deputado quase não varia (a emenda individual é igual para todos, art. 166 da
  Constituição); o grau varia muito. O município grande é hub (recebe de muitos), mas recebe menos por eleitor: as
  26 capitais têm 21,7% dos eleitores e recebem 3,9% do dinheiro.
- **Voto forte:** do lado dos municípios, a rede real se parece com a aleatória. Não existe o município onde todo
  deputado tem voto forte; o hub do dinheiro não tem equivalente no voto.
- **Espalhar rende voto?** Não há diferença clara: crescimento do voto e reeleição são parecidos entre quem
  concentra e quem espalha (Spearman 0,08, p = 0,14).
- **Distâncias e intermediação (aula 4):** dentro do estado a rede é um mundo pequeno (SP: <d> = 2,5). Entre estados
  a distância cresce (<d> = 7,1 no maior componente, contra 3,5 numa rede aleatória do mesmo tamanho). Quem tem
  maior intermediação são as pontes entre estados (ex.: Porto Alegre; Junio Amaral, de MG, que mandou para Estrela-RS).

Figuras: `03_graus_dinheiro.png`, `03_forca_municipios.png`, `03_deputados_grau_forca.png`.

### Colegas de partido e de chapa (`04`)

Projeção deputado–deputado (aula 2), dentro de cada estado: o peso é o número de municípios que os dois financiam
(dinheiro) ou em que os dois têm voto forte (voto). Medimos quanto desse peso fica entre colegas e a modularidade
da divisão por partido (aula 5), e comparamos com partidos sorteados entre os deputados do mesmo estado (aula 3).

- **Dinheiro:** colegas de partido financiam os mesmos municípios 1,11× o acaso (p = 0,007). É pouco e se concentra
  em poucos estados. O maior caso é o PL do Maranhão: 21 municípios em comum por par, contra 5 entre dois deputados
  quaisquer do estado.
- **Não é só geografia:** com bases eleitorais à mesma distância, colegas de partido ainda coincidem 1,14× mais que
  pares de chapas diferentes. Com partidos sorteados essa razão fica entre 0,96 e 1,05.
- **Federação não junta:** parceiros de federação de partidos diferentes coincidem como pares quaisquer (0,97×).
- **Voto:** colegas de chapa em 2026 têm voto forte nos mesmos municípios como o acaso (1,04×). Em 4 estados ficam
  abaixo (MA, PB, GO, PI), o que sugere divisão de território, mas é sinal fraco.
- **Comunidades:** a rede de co-financiamento é pouco modular (Q médio 0,036; em 11 de 26 estados o Louvain não
  separa nada). As comunidades não seguem partido (pureza 30% contra 29% no acaso); seguem região (bases a 78 km
  dentro da comunidade, contra 96 km num par qualquer). Em MG, as três maiores desenham o sul, o norte/centro e o leste.

Figuras: `04_colegas_por_uf.png`, `04_mapa_MG.png`.

### Predição de links (`05`)

As duas direções da pergunta como predição de links. Cada par deputado × município do painel recebe notas
calculadas na rede bipartida de voto forte de 2022 da UF, agrupadas pela propriedade da rede que usam: peso da
ligação (fatia, z), local (vizinhos em comum, Jaccard, Adamic-Adar, alocação de recursos, adaptados ao bipartido
pelos caminhos d – m' – d' – m), global (ligação preferencial, Katz), meso-escala (mesma comunidade do Louvain),
centralidade (PageRank do município) e a camada dinheiro. A curva ROC/AUC mede se a nota separa os pares que têm a
ligação dos que não têm (0,5 = chute, 1 = acerto total); a regressão logística é testada em deputados fora do treino.

| Tarefa | Estrutura toda | Dinheiro | Estrutura + dinheiro |
|---|---|---|---|
| P1. onde vai o dinheiro | 0,77 | — | — |
| P2. onde nasce voto forte em 2026 | 0,71 | 0,69 | 0,79 |
| P3. onde o voto forte de 2022 se perde | 0,74 | 0,72 | 0,79 |

- **Voto → dinheiro:** a melhor pista é a fatia de 2022 (0,76); a forma da rede acrescenta pouco.
- **Voto forte novo:** com emenda, 32% dos pares viram voto forte; sem, 5,6%. O dinheiro acrescenta +0,08 de AUC a
  toda a estrutura de 2022 (positivo nos 20 sorteios). Com a mesma força em 2022, com emenda vira 3,4 a 8,1 vezes mais.
- **Voto forte perdido:** 19% com emenda, 53% sem; a diferença se mantém nos 5 quintis de força.
- **Entre as famílias de estrutura**, fora o peso da ligação, a local é a que mais prevê; comunidades e centralidade
  ficam perto do chute para o voto novo.
- Na rede de voto forte, o Louvain separa cada estado em 4 a 8 territórios (Q de 0,17 a 0,37).
- Mesma ressalva da 02: é associação, não causa.

Figuras: `05_roc.png`, `05_familias.png`, `05_faixas.png`.

### A rede no tempo (`06`)

A camada dinheiro separada pelo ano do pagamento (2024, 2025 e 2026 até setembro): três fotografias da mesma rede.
Em cada ano, graus contra a G(N, L) da UF e sobreposição com o voto forte 2022 contra o curveball do ano.

| Ano | Ligações | Em voto forte 2022 | Acaso | Ligações novas em voto forte |
|---|---|---|---|---|
| 2024 | 8.854 | 59,0% | 22,1% | — |
| 2025 | 16.523 | 49,1% | 21,2% | 41,1% |
| 2026 | 14.942 | 46,9% | 21,2% | 30,6% |

- **Perto da eleição, o dinheiro sai da base**, sobretudo nas ligações novas; continua acima do acaso nos três anos.
- **O voto forte novo aparece onde o dinheiro chega:** dos pares que não eram voto forte em 2022, viraram voto
  forte 29% (primeira emenda em 2024), 35% (2025) e 30% (2026), contra 6% sem emenda, com a mesma força em 2022.
- Ressalvas: 2024 teve eleição municipal; 2026 vai só até setembro; em 2024 não há como separar ligações novas.

Figura: `06_rede_no_tempo.png`.

### Disputa dentro do município (`07`)

Nos 4.854 municípios com 2 ou mais deputados do painel mandando emenda, o peso relativo de cada deputado é a parte
do dinheiro do município que veio dele (peso da ligação ÷ força do município). Compara o maior financiador com os
demais, no ganho de fatia de 2022 para 2026 (IC 95% por bootstrap de deputados).

- **Quem manda mais leva o voto:** com a mesma força em 2022, o maior financiador ganha +4,3 p.p. a mais (+3,5 a +5,1).
- **Mesmo deputado:** onde ele é o maior financiador, ganha +4,9 p.p. a mais do que onde não é (406 deputados).
- **Não é só o valor:** com a mesma força e a mesma dose, +3,9 p.p.; mas a vantagem aparece com dose alta
  (acima de R$ 87 por eleitor: +4,6; até R$ 27: +0,4, igual a zero).
- **Disputa maior, vantagem menor:** +6,7 com 2 financiadores, +4,7 com 3 a 5, +2,9 com 6 ou mais.
- Associação, não causa.

Figura: `07_disputa.png`.

## Reprodutibilidade

Rodar de novo dá exatamente os mesmos números: os sorteios usam semente fixa e `base.py` fixa a ordem dos
conjuntos de texto do Python (`PYTHONHASHSEED=0`), que mudaria empates em tabelas e as comunidades do Louvain.

## Trabalhos futuros

- **Prefeito aliado:** cruzar com o partido do prefeito eleito em 2024 (TSE) para separar o efeito da emenda do
  efeito da aliança local. É o principal passo para ir de associação a causa.
- **Placebo:** a emenda do deputado X mexe no voto de *outros* deputados no mesmo município? Se mexer em todo mundo,
  o efeito é do município (prefeito, ciclo local) e não da emenda.
