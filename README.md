# Trabalho 2 - Inteligência Artificial

Disciplina G05IART0.02, CEFET-MG, 2026/2. Dupla: **Elcio Amorim** e **Kauã**.

O trabalho tem duas investigações computacionais independentes, implementadas em Python:

| Parte | Tema | Métodos |
| --- | --- | --- |
| 1. Aprendizado supervisionado | Classificação das variedades de arroz da base **Rice (Cammeo and Osmancik), UCI ID 545** | Árvore de Decisão, KNN, SVM, Random Forest e AdaBoost |
| 2. Computação natural | Problema **44. Montagem de prova a partir de banco de questões equilibrando dificuldade e tópicos** | Algoritmo Genético, PSO binário e CLONALG, com busca aleatória como referência |

Todos os números deste documento foram produzidos pelos comandos da seção [Como reproduzir](#como-reproduzir) e estão salvos em `results/`.

## Sumário

1. [Estrutura do repositório](#estrutura-do-repositório)
2. [Instalação](#instalação)
3. [Como reproduzir](#como-reproduzir)
4. [Parte 1: classificação de Rice](#parte-1-classificação-de-rice)
5. [Parte 2: montagem de prova](#parte-2-montagem-de-prova-problema-44)
6. [Testes automatizados](#testes-automatizados)
7. [Reprodutibilidade, sementes e ambiente](#reprodutibilidade-sementes-e-ambiente)
8. [Limitações](#limitações)
9. [Referências](#referências)

## Estrutura do repositório

```text
trabalho2-ia/
  README.md                          este documento
  requirements.txt                   dependências com versões fixadas
  configs/
    optimization_instances.json      cenários da Parte 2 (K, T, extensão, tópicos)
  data/
    README.md                        origem, licença, hash e auditoria de Rice
    optimization/questions.csv       banco com 80 questões da Parte 2
    raw/, processed/                 locais (não versionados): ARFF e partições
  notebooks/
    eda.ipynb                        análise exploratória de Rice (somente treino)
  src/
    supervised/
      data.py                        download com conferência de hash e leitura do ARFF
      prepare.py                     auditoria e divisão treino/teste persistida
      preprocess.py                  folds comuns e pipelines
      train_models.py                grades, validação cruzada, ablação e protocolo congelado
      evaluate.py                    avaliação única no teste e figuras
    optimization/
      problem.py                     instâncias, objetivo, violações e comparador
      repair.py                      reparo estrutural comum
      evaluation.py                  orçamento de avaliações e histórico
      genetic.py                     Algoritmo Genético
      swarm.py                       PSO binário
      immune.py                      CLONALG
      experiment.py                  executor dos experimentos e busca aleatória
      analyze.py                     tabelas e figuras da comparação
  tests/                             testes das regras próprias do projeto
  results/
    p1_protocolo_congelado.json      escolhas da Parte 1 antes do teste
    tables/                          tabelas das duas partes
    figures/                         figuras das duas partes
    runs/piloto/, runs/final/        registros brutos de cada execução da Parte 2
```

## Instalação

Requisitos: Python 3.13 e acesso à internet para baixar Rice uma vez. Na raiz do repositório, em PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Em Linux ou macOS, troque `.\.venv\Scripts\python.exe` por `.venv/bin/python`. Todos os caminhos usados pelo código são relativos à raiz do repositório.

Dependências (`requirements.txt`): numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2 e ipykernel 7.4.0. Os algoritmos da Parte 2 usam apenas numpy; nenhuma biblioteca de meta-heurísticas é utilizada.

## Como reproduzir

Os comandos abaixo, na ordem, regeneram todos os resultados. O tempo indicado foi medido no equipamento descrito em [Reprodutibilidade](#reprodutibilidade-sementes-e-ambiente).

| Passo | Comando | Saída | Tempo |
| --- | --- | --- | --- |
| 1. Baixar Rice e conferir o hash | `python -m src.supervised.data` | `data/raw/rice/` | segundos |
| 2. Auditar e reservar o teste | `python -m src.supervised.prepare` | `data/processed/split_manifest.json` | segundos |
| 3. Análise exploratória | abrir `notebooks/eda.ipynb` e executar todas as células | `results/figures/p1_eda_*.png` | segundos |
| 4. Validação cruzada e congelamento | `python -m src.supervised.train_models` | `results/tables/p1_cv_*.csv`, `p1_scaling.csv`, `results/p1_protocolo_congelado.json` | cerca de 1 min |
| 5. Avaliação única no teste | `python -m src.supervised.evaluate` | `results/tables/p1_test_*.csv`, `p1_confusion_matrices.csv`, figuras `p1_*.png` | segundos |
| 6. Piloto da Parte 2 | `python -m src.optimization.experiment --fase piloto` | `results/runs/piloto/` | cerca de 5 s |
| 7. Comparação final da Parte 2 | `python -m src.optimization.experiment --fase final` | `results/runs/final/` | cerca de 2,5 min |
| 8. Tabelas e curvas da Parte 2 | `python -m src.optimization.analyze` | `results/tables/p2_summary.csv`, `results/figures/p2_*.png` | segundos |
| 9. Testes | `python -m unittest discover -s tests -t .` | 40 testes | cerca de 2 s |

Use sempre o Python do ambiente virtual, por exemplo `.\.venv\Scripts\python.exe -m src.supervised.data`. O passo 1 recusa um arquivo cujo SHA-256 seja diferente do registrado. Os passos 5, 7 e 8 só leem arquivos gerados pelos passos anteriores.

---

## Parte 1: classificação de Rice

### 1.1 Base de dados

| Campo | Valor |
| --- | --- |
| Nome | Rice (Cammeo and Osmancik) |
| Fonte | [UCI Machine Learning Repository, ID 545](https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik), DOI [10.24432/C5MW4Z](https://doi.org/10.24432/C5MW4Z) |
| Autoria | Ilkay Cinar e Murat Koklu (2019) |
| Licença | CC BY 4.0 |
| Arquivo | `Rice_Cammeo_Osmancik.arff`, SHA-256 `1af97883100c89de2ea2972f7a28d428f4f1c14711a61defc0b0569e9eb65665` |
| Registros | 3.810 grãos: 1.630 Cammeo (42,8%) e 2.180 Osmancik (57,2%) |
| Atributos | 7 medidas numéricas extraídas de imagens: `Area`, `Perimeter`, `Major_Axis_Length`, `Minor_Axis_Length`, `Eccentricity`, `Convex_Area`, `Extent` |
| Alvo | `Class` (Cammeo ou Osmancik) |
| Tarefa | Classificação binária |

**Por que esta base.** É uma base real, tabular e numérica, de tamanho adequado para validar cinco famílias de modelos com grades de hiperparâmetros em poucos minutos. As medidas têm escalas muito diferentes (área em milhares de px², extensão entre 0 e 1), o que permite observar o efeito da padronização em KNN e SVM, como pede o enunciado. As classes são moderadamente desbalanceadas, o que justifica métricas macro.

**Auditoria de integridade** (`src/supervised/prepare.py`, registrada no manifesto): zero valores ausentes, zero infinitos, zero linhas repetidas e zero repetições do vetor de sete medidas. Nenhuma linha foi removida ou alterada. Mais detalhes em [data/README.md](data/README.md).

### 1.2 Separação treino/teste e validação

1. **Teste reservado antes de qualquer ajuste.** Divisão estratificada 80/20 com semente 2026: 3.048 registros de treino (1.304 Cammeo e 1.744 Osmancik) e 762 de teste (326 e 436). Os IDs das linhas ficam em `data/processed/split_manifest.json`, junto com o hash do ARFF. O carregador confere que o ARFF corresponde ao manifesto e que treino e teste não se sobrepõem.
2. **Cinco folds estratificados no treino** (`StratifiedKFold`, `shuffle=True`, semente 2027), materializados uma vez e reutilizados por todos os modelos, configurações e ablações. Como a auditoria não encontrou medidas repetidas, não foi necessária a variante por grupos, que o código usaria automaticamente se houvesse duplicidades.
3. **Pré-processamento dentro do Pipeline** (`src/supervised/preprocess.py`). Em cada fold, transformações como o `StandardScaler` são ajustadas apenas na parte de treino daquele fold. Isso evita vazamento de informação da validação e do teste. Não houve imputação (sem ausências) nem codificação (todas as entradas são numéricas).
4. **Teste usado uma única vez**, depois de congelar as escolhas.

### 1.3 Análise exploratória (somente treino)

O notebook [`notebooks/eda.ipynb`](notebooks/eda.ipynb) usa apenas a partição de treino e gera as figuras `results/figures/p1_eda_*.png`.

- **Classes.** 42,8% Cammeo e 57,2% Osmancik. Um classificador que sempre responde Osmancik teria 57,2% de acurácia e F1 macro de 0,364. Por isso a acurácia sozinha não basta, e a seleção usa F1 macro.
- **Separação por atributo** (`p1_eda_histogramas_por_classe.png`). O eixo maior, o perímetro, a área e a área convexa têm distribuições bem deslocadas entre as variedades, com uma faixa de sobreposição entre os picos. A excentricidade separa com mais sobreposição. O eixo menor e a extensão se sobrepõem quase totalmente. Nenhum atributo isolado separa as classes sem erro.
- **Medianas no treino.** Eixo maior: Cammeo 205,5 px e Osmancik 175,6 px. Eixo menor: 88,8 e 84,8 px. Área: 14.239 e 11.571 px².
- **Escalas** (`p1_eda_distribuicao_de_medidas.png`). A área varia de 7.551 a 18.913 px²; a extensão, de 0,497 a 0,861. Essa diferença de ordens de grandeza afeta métodos baseados em distância e produto interno.
- **Correlações** (`p1_eda_correlacoes.png`). Há um bloco de medidas de tamanho muito correlacionadas: área e área convexa (0,999), perímetro e eixo maior (0,972), área e perímetro (0,967). A extensão é praticamente descorrelacionada das demais. As sete entradas foram mantidas, sem seleção de atributos nem PCA, para que a comparação use a base completa.
- **Valores extremos.** Pontos fora dos bigodes dos boxplots são grãos plausíveis, não erros de medição, e permanecem nos dados.

### 1.4 Modelos e grades de hiperparâmetros

Implementação em `src/supervised/train_models.py`. Os modelos estocásticos usam semente 2028.

| Modelo | Pré-processamento | Grade | Configurações |
| --- | --- | --- | ---: |
| Árvore de Decisão | nenhum | `max_depth` ∈ {3, 5, sem limite}; `min_samples_leaf` ∈ {1, 5}; `criterion` ∈ {gini, entropy} | 12 |
| KNN | `StandardScaler` | `n_neighbors` ∈ {3, 5, 11}; `weights` ∈ {uniform, distance} | 6 |
| SVM | `StandardScaler` | linear com `C` ∈ {0,1; 1; 10}; RBF com `C` ∈ {0,1; 1; 10} e `gamma` ∈ {scale, 0,1} | 9 |
| Random Forest | nenhum | `n_estimators` ∈ {100, 200}; `max_depth` ∈ {sem limite, 8}; `min_samples_leaf` ∈ {1, 3} | 8 |
| AdaBoost | nenhum | `n_estimators` ∈ {50, 100, 200}; `learning_rate` ∈ {0,5; 1,0}; estimador-base: árvore de profundidade 1 | 6 |

Total: **41 configurações**, **205 ajustes** de validação (41 × 5 folds) e **5 reajustes** finais, um por família.

- **Árvore, Random Forest e AdaBoost** comparam um atributo com um limiar em cada divisão, então a escala não altera as partições e não foi aplicada.
- **Random Forest** treina cada árvore em uma amostra bootstrap e sorteia um subconjunto de atributos em cada divisão. A média das árvores reduz a variância de uma árvore única.
- **AdaBoost** treina tocos de decisão em sequência. A cada passo, aumenta o peso dos exemplos que o conjunto atual erra, e cada toco recebe um peso de voto pela sua taxa de erro.

**Critério de seleção, fixado antes dos experimentos.** Maior F1 macro médio nos cinco folds. Se a diferença for de até 1e-6, vence o menor desvio-padrão e, persistindo o empate, a configuração que aparece primeiro na grade. O teste nunca é usado para escolher. Esse desempate é implementado em `select_best` e verificado por testes.

Uma **referência de classe majoritária** (`DummyClassifier`) foi avaliada nos mesmos folds apenas para contextualizar os números.

### 1.5 Resultados da validação cruzada (treino)

Média ± desvio-padrão nos cinco folds da configuração escolhida de cada modelo (`results/tables/p1_cv_summary.csv`; todas as 41 configurações, por fold, estão em `p1_cv_candidates.csv`):

| Modelo | Configuração escolhida | Acurácia | Precisão macro | Revocação macro | F1 macro |
| --- | --- | ---: | ---: | ---: | ---: |
| Árvore de Decisão | entropy, `max_depth=3`, `min_samples_leaf=5` | 0,9272 ± 0,0079 | 0,9252 | 0,9267 | 0,9258 ± 0,0080 |
| KNN | `k=11`, uniform | 0,9255 ± 0,0079 | 0,9248 | 0,9235 | 0,9239 ± 0,0080 |
| **SVM** | **linear, `C=1`** | **0,9314 ± 0,0057** | **0,9306** | **0,9300** | **0,9300 ± 0,0058** |
| Random Forest | 100 árvores, `max_depth=8`, `min_samples_leaf=1` | 0,9249 ± 0,0092 | 0,9236 | 0,9232 | 0,9232 ± 0,0094 |
| AdaBoost | 200 estimadores, `learning_rate=0,5` | 0,9275 ± 0,0077 | 0,9259 | 0,9267 | 0,9261 ± 0,0077 |
| Referência: classe majoritária | — | 0,5722 | 0,2861 | 0,5000 | 0,3639 |

Figura: `results/figures/p1_cv_comparison.png`.

Observações da validação:

- **Pela validação, o modelo preferido é o SVM linear com `C=1`.** As cinco famílias ficam entre 0,923 e 0,930 de F1 macro, e as diferenças entre elas são menores que um desvio-padrão entre folds.
- **Árvore.** As árvores rasas (profundidade 3) foram as melhores, de 0,9254 a 0,9258. As árvores sem limite de profundidade caíram para 0,884 a 0,901 e tiveram o maior desvio entre folds (até 0,019): sem limite, a árvore se ajusta ao ruído do treino.
- **KNN.** O F1 aumenta com o número de vizinhos: k=3 dá 0,907 a 0,908, k=5 dá 0,918 e k=11 dá 0,924. Mais vizinhos suavizam a fronteira na região em que as classes se sobrepõem. O peso por distância praticamente não mudou o resultado.
- **SVM.** Todas as nove configurações ficaram entre 0,927 e 0,930. O kernel linear basta, o que é coerente com a separação aproximadamente linear vista no eixo maior e no perímetro.
- **Ensembles.** O AdaBoost (0,9261) ficou praticamente empatado com a árvore escolhida (0,9258). A Random Forest (0,9232) ficou ligeiramente abaixo dela, dentro da variação entre folds. Nesta base, combinar árvores não trouxe ganho mensurável sobre uma árvore rasa bem regularizada.

### 1.6 Efeito da padronização (KNN e SVM)

Comparação pré-definida no treino, com os mesmos folds. Em cada par, a única diferença é o `StandardScaler` no Pipeline (`results/tables/p1_scaling.csv`, figura `p1_scaling.png`):

| Modelo | Sem padronização: F1 macro | Com `StandardScaler`: F1 macro | Diferença |
| --- | ---: | ---: | ---: |
| KNN (k=5, uniform) | 0,8808 ± 0,0130 | 0,9182 ± 0,0056 | +0,037 |
| SVM RBF (C=1, gamma=scale) | 0,8787 ± 0,0071 | 0,9275 ± 0,0064 | +0,049 |

Sem padronização, a distância euclidiana é dominada por `Area` e `Convex_Area`, que estão em milhares de px². Medidas como `Eccentricity` e `Extent`, abaixo de 1, quase não contribuem. Padronizar dá a cada atributo a mesma escala e melhorou os dois métodos, além de reduzir a variação entre folds no KNN. No SVM, `gamma="scale"` já leva em conta a variância global dos dados, mas não corrige a diferença de escala entre atributos: o ganho vem da padronização por atributo.

### 1.7 Interpretação da árvore

A árvore escolhida tem profundidade 3, então ela própria é legível e não foi preciso um modelo explicativo à parte (`results/figures/p1_tree.png` e `results/tables/p1_tree_rules.txt`).

- A primeira divisão é `Major_Axis_Length <= 190,641`. À esquerda ficam 1.703 grãos, dos quais 1.616 são Osmancik. À direita ficam 1.345 grãos, dos quais 1.217 são Cammeo.
- As divisões seguintes usam o eixo maior e o perímetro, mas **todas as folhas de cada lado preveem a mesma classe**. Elas apenas refinam a pureza dos nós; a regra de decisão efetiva é uma só: *grão com eixo maior acima de cerca de 190,6 px é Cammeo; caso contrário, Osmancik*.
- A importância de atributos por redução de impureza (`p1_feature_importance.csv` e `.png`) confirma isso: na árvore, o eixo maior concentra 0,93 e o perímetro 0,07. A Random Forest distribui a importância entre perímetro (0,31), eixo maior (0,29), área convexa (0,16) e área (0,12), porque essas medidas são intercambiáveis, como mostrou a matriz de correlação. O AdaBoost concentra 0,74 no eixo maior.
- A importância descreve como cada modelo usa os atributos; não indica causa.

### 1.8 Avaliação final no teste reservado

Antes de abrir o teste, `train_models.py` gravou `results/p1_protocolo_congelado.json` com as cinco configurações escolhidas, o critério de seleção, o hash do ARFF e do manifesto, as sementes e as versões das bibliotecas. Em seguida, `evaluate.py` reajustou cada configuração no treino completo e avaliou os cinco modelos uma única vez nos 762 registros de teste (`results/tables/p1_test_metrics.csv`; predições linha a linha em `p1_test_predictions.csv`):

| Modelo | Acurácia | Precisão macro | Revocação macro | F1 macro |
| --- | ---: | ---: | ---: | ---: |
| Árvore de Decisão | 0,9213 | 0,9184 | 0,9219 | 0,9199 |
| KNN | 0,9252 | 0,9247 | 0,9223 | 0,9234 |
| **SVM** | **0,9291** | **0,9282** | **0,9269** | **0,9275** |
| Random Forest | 0,9239 | 0,9232 | 0,9211 | 0,9221 |
| AdaBoost | 0,9239 | 0,9228 | 0,9215 | 0,9221 |

**Matrizes de confusão no teste** (linhas: classe real; colunas: prevista; figura `p1_confusion_matrices.png`, contagens em `p1_confusion_matrices.csv`):

| Modelo | Cammeo → Cammeo | Cammeo → Osmancik | Osmancik → Cammeo | Osmancik → Osmancik |
| --- | ---: | ---: | ---: | ---: |
| Árvore de Decisão | 302 (92,6%) | 24 (7,4%) | 36 (8,3%) | 400 (91,7%) |
| KNN | 294 (90,2%) | 32 (9,8%) | 25 (5,7%) | 411 (94,3%) |
| SVM | 297 (91,1%) | 29 (8,9%) | 25 (5,7%) | 411 (94,3%) |
| Random Forest | 294 (90,2%) | 32 (9,8%) | 26 (6,0%) | 410 (94,0%) |
| AdaBoost | 295 (90,5%) | 31 (9,5%) | 27 (6,2%) | 409 (93,8%) |

### 1.9 Discussão da Parte 1

- **Melhor modelo.** O SVM linear foi o preferido pela validação (F1 macro 0,9300) e também teve o maior F1 macro no teste (0,9275). O teste confirma a escolha, mas a posição no teste é apenas uma observação: as escolhas foram feitas só com o treino, e nada foi reajustado depois de ver o teste.
- **CV e teste são coerentes.** Todos os modelos tiveram no teste valores próximos aos da validação, com quedas de 0,000 a 0,006 no F1 macro. A média de validação do melhor candidato de cada grade tende a ser levemente otimista, porque ele foi escolhido entre vários; o teste é a estimativa independente.
- **Ensembles versus árvore.** No teste, Random Forest e AdaBoost (0,9221) superaram a árvore (0,9199) em 0,002 de F1 macro, isto é, cerca de dois grãos a mais classificados corretamente em 762. Na validação, a ordem foi outra. Nesta base, a diferença está dentro da variação esperada e os ensembles custam mais para treinar (100 a 200 estimadores contra uma árvore de 15 nós), sem ganho claro de desempenho. A vantagem da árvore é a interpretabilidade: uma única regra sobre o eixo maior explica quase todas as decisões.
- **Tipos de erro.** A árvore erra mais Osmancik como Cammeo (36) e menos Cammeo como Osmancik (24). Os demais modelos invertem esse padrão: erram mais Cammeo, a classe minoritária. Isso indica que a regra única da árvore desloca a fronteira para o lado de Cammeo, enquanto os modelos que combinam atributos favorecem a classe majoritária.
- **Desbalanceamento.** A proporção 43/57 é moderada. A referência majoritária mostra por que a acurácia sozinha engana (57% sem aprender nada), enquanto o F1 macro dessa referência é 0,36. Precisão e revocação macro ficaram próximas em todos os modelos, sem sacrificar uma classe.
- **Padronização.** Para KNN e SVM, a escala é decisiva: sem ela o F1 macro cai de 0,04 a 0,05. Para os modelos de árvore, ela não faria diferença.

---

## Parte 2: montagem de prova (problema 44)

### 2.1 O problema

**44. Montagem de prova a partir de banco de questões equilibrando dificuldade e tópicos.** Dado um banco de questões com tópico, dificuldade e tempo estimado, escolher exatamente K questões para uma prova cuja dificuldade média fique próxima de um alvo e cuja distribuição de tópicos fique próxima da desejada, respeitando o tempo máximo e a cobertura mínima de cada tópico. Objetivo: minimizar o desvio de dificuldade e de tópicos.

### 2.2 Banco de questões e cenários

**Banco** (`data/optimization/questions.csv`): 80 questões de fundamentos de programação em Python escritas pela dupla, cada uma com enunciado curto, tópico, dificuldade, tempo estimado e conceitos cobertos.

- **Tópicos:** variáveis e expressões, controle de fluxo, funções e coleções.
- **Distribuição:** 20 questões por tópico, 4 por nível de dificuldade em cada tópico.
- **Rubrica de dificuldade, de 1 a 5:** 1 = reconhecimento direto; 2 = aplicação simples; 3 = interpretação com mais de uma etapa; 4 = integração de conceitos; 5 = raciocínio ou depuração com várias etapas.
- **Tempo estimado:** cresce com a dificuldade, mas não é uma cópia dela. Médias: 1,0 min no nível 1; 2,2 no nível 2; 3,5 no nível 3; 4,7 no nível 4; 6,6 no nível 5.

Dificuldade e tempo são estimativas didáticas da dupla, sem calibração com alunos.

**Entradas pedagógicas de cada prova:**

| Entrada | Símbolo | Significado |
| --- | --- | --- |
| Número de questões | K | quantidade exata de itens |
| Dificuldade geral | D_base | dificuldade de referência, de 1 a 5 |
| Tempo máximo | T | limite da prova, em minutos |
| Extensão do conteúdo | e | 0 = conteúdo curto; 1 = conteúdo extenso |

**Alvo de dificuldade.** É calculado **uma vez, antes da busca**: `D_alvo = clip(D_base + 1 × (1 − 2e), 1, 5)`. Conteúdo extenso gera uma prova mais tranquila; conteúdo curto permite uma prova mais difícil.

**Cenários** (`configs/optimization_instances.json`): os três usam o banco completo, quatro tópicos com proporção desejada de 25% cada, pelo menos uma questão por tópico e `D_base = 3`.

| Cenário | K | T (min) | e | D_alvo | Intenção |
| --- | ---: | ---: | ---: | ---: | --- |
| I01-curto | 10 | 40 | 0 | 4 | conteúdo curto, prova mais difícil |
| I02-medio | 15 | 55 | 0,5 | 3 | situação intermediária |
| I03-extenso | 20 | 70 | 1 | 2 | conteúdo extenso, prova mais tranquila |

### 2.3 Formulação matemática

**Variáveis e representação.** `x_i ∈ {0, 1}` para cada questão i = 1..80: 1 se a questão entra na prova. Uma prova candidata é uma máscara binária de 80 posições. A ordem de apresentação das questões escolhidas é uma permutação reproduzível gerada na saída por um fluxo aleatório separado. Ela não altera o custo, porque tempo, dificuldade média e distribuição de tópicos dependem só do conjunto.

Para uma máscara x, com tópico `c_i`, dificuldade `d_i` e tempo `t_i` de cada questão:

```text
n(x)       = Σ x_i                            número de questões
tempo(x)   = Σ t_i · x_i                      minutos totais
q_k(x)     = Σ x_i · [c_i = k]                questões do tópico k
d_media(x) = Σ d_i · x_i / n(x)               dificuldade média
```

**Objetivo original (minimizar):**

```text
E_dificuldade = |d_media(x) − D_alvo| / 4                 (4 = amplitude da escala 1..5)
E_topicos     = 0,5 · Σ_k |q_k(x)/n(x) − p_k|              (distância de variação total)
J(x)          = 0,7 · E_dificuldade + 0,3 · E_topicos       (J ∈ [0, 1])
```

Os dois componentes ficam entre 0 e 1. A dificuldade tem peso maior porque é a entrada pedagógica principal; o equilíbrio de tópicos também é garantido em parte pela cobertura mínima. Para a máscara vazia, define-se J = 1, sem divisão por zero.

**Restrições (viabilidade):**

```text
n(x) = K                      quantidade exata
tempo(x) ≤ T                  tempo máximo
q_k(x) ≥ l_k  para todo k     cobertura mínima de cada tópico (l_k = 1)
```

**Penalização e custo de busca.** Cada violação é normalizada:

```text
V_quantidade = |n(x) − K| / K
V_tempo      = max(0, tempo(x) − T) / T
V_cobertura  = Σ_k max(0, l_k − q_k(x)) / Σ_k l_k
P(x) = V_quantidade + V_tempo + V_cobertura
F(x) = J(x) + 10 · P(x)
```

**Comparador comum.** Como uma penalidade finita não garante sozinha que toda prova inviável seja pior que toda viável, os três métodos comparam soluções assim:

1. toda solução viável vence qualquer inviável;
2. entre viáveis, vence o menor J;
3. entre inviáveis, vence o menor F.

J, P e F ficam em campos separados nos resultados; o valor reportado é sempre o objetivo original J da melhor prova **viável**.

**Decisões de formulação da dupla:**

- **Penalização das violações.** Estourar o tempo, errar a quantidade ou deixar um tópico sem questão gera penalidade, igual para AG, PSO e CLONALG. O tempo não é corrigido pelo reparo: uma prova acima de T continua inviável e penalizada.
- **Máscara e aleatoriedade.** A máscara indica *quais* questões entram. A aleatoriedade vem da amostragem inicial sobre o banco inteiro e dos operadores; nenhuma prova é montada pegando as primeiras linhas do banco.
- **Dificuldade fixa.** O alvo e a dificuldade cadastrada das questões nunca são alterados durante a busca. Os métodos, inclusive o CLONALG, apenas aproximam a média do alvo; não há bônus por escolher questões difíceis.

Implementação: `src/optimization/problem.py` (`evaluate`, `sort_key`, `is_better`).

### 2.4 Componentes comuns aos três métodos

- **Avaliador determinístico** (`problem.evaluate`): a mesma máscara sempre produz o mesmo J, P, F e viabilidade.
- **Reparo estrutural** (`repair.py`), aplicado a toda solução nova:
  1. se há questões demais, remove ao acaso, sem retirar questões que garantem o mínimo de um tópico;
  2. se há questões de menos, acrescenta ao acaso, primeiro dos tópicos descobertos;
  3. se ainda falta um tópico, troca uma questão de um tópico com excedente por uma do tópico faltante.

  Cada troca reduz a falta em uma unidade, então o reparo sempre termina. O reparo não consulta J nem F: não é uma busca local disfarçada. O tempo não é reparado.
- **Inicialização aleatória** (`random_mask`): sorteia K questões do banco inteiro, sem reposição, e repara a cobertura.
- **Orçamento de avaliações** (`evaluation.py`): toda chamada ao avaliador conta, incluindo a população inicial, os descendentes, as novas posições, os clones e a renovação. Não há cache: candidatos repetidos também consomem orçamento. A execução para exatamente no limite, mesmo no meio de uma geração. O componente guarda o melhor viável, a avaliação em que surgiu o primeiro viável e o histórico do melhor J viável. Antes do primeiro viável, a curva fica vazia, nunca zero.

### 2.5 Algoritmo Genético (`genetic.py`)

| Componente | Escolha |
| --- | --- |
| Indivíduo | máscara binária de 80 posições |
| População | 40 indivíduos, sorteados com `random_mask` |
| Seleção | torneio de tamanho 3 com o comparador comum |
| Cruzamento | uniforme com probabilidade 0,8: cada posição vem de um dos pais por sorteio; caso contrário, o filho é cópia do primeiro pai |
| Mutação | probabilidade 0,2 por filho: troca uma questão escolhida por uma não escolhida, de qualquer tópico |
| Reparo | reparo comum após cruzamento e mutação |
| Substituição | geracional com elitismo: os 2 melhores passam sem nova avaliação e 38 filhos completam a população |
| Parada | orçamento de avaliações |

O cruzamento uniforme pode gerar filhos com mais ou menos de K questões; o reparo devolve a quantidade correta. A mutação por troca preserva K e permite mudar a distribuição de tópicos.

### 2.6 PSO binário (`swarm.py`)

Adaptação da versão binária de Kennedy e Eberhart (1997). Cada partícula tem uma **posição binária** (a máscara), uma **velocidade real** por questão, a **melhor posição individual** (pbest) e acesso à **melhor posição coletiva** (gbest).

```text
v ← w·v + c1·r1·(pbest − x) + c2·r2·(gbest − x)      r1, r2 ~ U(0,1) por posição
v ← clip(v, −4, 4)
P(x_i = 1) = 1 / (1 + e^(−v_i))                        sigmoide
x_i ← 1 se U(0,1) < P(x_i = 1), senão 0                sorteio independente por bit
x ← reparo(x)
```

Parâmetros: 40 partículas, inércia w = 0,7, c1 = c2 = 1,5, velocidade inicial em U(−1, 1) e limite de velocidade ±4. A velocidade alta de um bit significa alta probabilidade de a questão entrar na prova. **A posição guardada e usada na próxima atualização é a máscara efetivamente avaliada, depois do reparo.** pbest e gbest são atualizados pelo comparador comum. O limite de velocidade é um controle do algoritmo; não tem relação com o limite de tempo da prova, que é tratado pela penalização.

### 2.7 CLONALG (`immune.py`)

Adaptação do algoritmo de seleção clonal de de Castro e Von Zuben (2002) para máscaras.

| Componente | Escolha |
| --- | --- |
| Anticorpo | máscara binária |
| População | 40 anticorpos aleatórios |
| Afinidade | `A = 1 / (1 + F)`; para viáveis, F = J, então menor J dá afinidade maior |
| Seleção | os 10 melhores pelo comparador comum (uma inviável nunca passa à frente de uma viável) |
| Clonagem | 5 clones por selecionado; os pais são preservados |
| Hipermutação | `h_max = max(2, ⌊K/3⌋)` e `h = max(1, ⌈h_max · (1 − A)⌉)` trocas de questão por clone, seguidas do reparo comum: quanto menor a afinidade, maior a mutação |
| Maturação | cada clone mutado é avaliado; pais e clones disputam juntos |
| Renovação | ficam os 36 melhores e entram 4 anticorpos novos sorteados e avaliados |
| Parada | orçamento de avaliações |

Os clones não alteram o alvo nem os metadados das questões e não recebem nenhum bônus por dificuldade. O CLONALG busca o menor J possível, isto é, a dificuldade média mais próxima do alvo fixo.

### 2.8 Busca aleatória de referência (`experiment.py`)

Sorteia máscaras com `random_mask` (mesmo reparo e mesmo avaliador) até esgotar o orçamento e guarda a melhor. Serve para mostrar quanto cada método ganha sobre uma busca sem aprendizado com o mesmo número de avaliações.

### 2.9 Protocolo experimental

| Item | Definição |
| --- | --- |
| Métodos | AG, PSO binário, CLONALG e busca aleatória |
| Cenários | I01-curto, I02-medio, I03-extenso |
| Execuções | 10 sementes independentes por método e cenário (101 a 110): 90 dos três métodos e 30 da referência, 120 no total |
| Orçamento | 5.000 avaliações da função objetivo por execução, iguais para todos, contando todos os candidatos avaliados |
| Fluxos aleatórios | cada combinação semente × método × cenário recebe um fluxo próprio derivado por `numpy.random.SeedSequence` |
| Ordem de execução | sequencial, em um processo, alternando a ordem dos métodos entre sementes |
| Curvas | melhor J viável a cada 100 avaliações (grade fixa definida antes dos resultados) |
| Conferência | depois da execução, `check_runs` confirma que cada execução usou exatamente 5.000 avaliações e reavalia cada melhor prova, conferindo viabilidade e J |

**Piloto antes do congelamento.** Rodado com as sementes 11 e 12 e 500 avaliações, fora da comparação final (`results/runs/piloto/`). Ele mostrou execução sem erros e prova viável já nas primeiras avaliações. Mostrou também que o I02-medio atinge J = 0,015 até na busca aleatória.

Esse valor é o **ótimo exato** do I02-medio. Com K = 15 e quatro tópicos de 25%, as cotas ideais (3,75 por tópico) não são inteiras. A melhor distribuição possível é 4/4/4/3, que dá `E_topicos = 0,5 × (3 × |4/15 − 0,25| + |3/15 − 0,25|) = 0,05`, logo `J ≥ 0,3 × 0,05 = 0,015`. As provas encontradas atingem esse valor com média de dificuldade exatamente 3.

Como o planejamento só previa mudar os cenários se todas as execuções achassem J = 0 imediatamente, os cenários, pesos e parâmetros foram mantidos sem alteração para a rodada final.

### 2.10 Resultados

Estatísticas do melhor J viável ao final das 5.000 avaliações, sobre as 10 sementes. Todas as 120 execuções encontraram prova viável, então todas as médias usam as 10 execuções (`results/tables/p2_summary.csv`; uma linha por execução em `results/runs/final/runs.csv`).

**I01-curto** (K = 10, T = 40 min, alvo 4):

| Método | Melhor J | Média ± desvio | Mediana (IQR) | Execuções no melhor conhecido (0,065) | Tempo médio (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AG | 0,0650 | 0,0895 ± 0,0148 | 0,0825 (0,0175) | 1/10 | 0,71 |
| PSO binário | 0,0825 | 0,1042 ± 0,0111 | 0,1000 (0,0150) | 0/10 | 3,45 |
| **CLONALG** | **0,0650** | **0,0772 ± 0,0118** | 0,0825 (0,0175) | **4/10** | 0,61 |
| Busca aleatória | 0,1150 | 0,1182 ± 0,0043 | 0,1175 (0,0000) | 0/10 | 0,54 |

**I02-medio** (K = 15, T = 55 min, alvo 3; ótimo exato 0,015):

| Método | Melhor J | Média ± desvio | Execuções no ótimo | Mediana de avaliações até o ótimo | Tempo médio (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AG | 0,0150 | 0,0150 ± 0,0000 | 10/10 | 150 | 0,69 |
| PSO binário | 0,0150 | 0,0150 ± 0,0000 | 10/10 | 400 | 2,97 |
| CLONALG | 0,0150 | 0,0150 ± 0,0000 | 10/10 | 100 | 0,64 |
| Busca aleatória | 0,0150 | 0,0150 ± 0,0000 | 10/10 | 150 | 0,51 |

**I03-extenso** (K = 20, T = 70 min, alvo 2; ótimo exato 0, pois 20 questões permitem 5 por tópico e média 2):

| Método | Melhor J | Média ± desvio | Mediana (IQR) | Execuções no ótimo | Mediana de avaliações até o ótimo | Tempo médio (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **AG** | **0,0000** | **0,0000 ± 0,0000** | 0,0000 (0,0000) | **10/10** | 400 | 0,69 |
| PSO binário | 0,0000 | 0,0119 ± 0,0053 | 0,0150 (0,0062) | 1/10 | 900 | 2,46 |
| **CLONALG** | **0,0000** | **0,0000 ± 0,0000** | 0,0000 (0,0000) | **10/10** | 400 | 0,60 |
| Busca aleatória | 0,0300 | 0,0380 ± 0,0066 | 0,0388 (0,0088) | 0/10 | — | 0,51 |

As avaliações até o ótimo são lidas na grade de 100 em 100 avaliações; "—" indica que nenhuma execução chegou ao ótimo. O desvio-padrão é amostral (ddof = 1).

**Viabilidade dos candidatos.** Todas as execuções acharam a primeira prova viável entre a 1ª e a 8ª avaliação, porque o reparo já garante quantidade e cobertura e só o tempo pode ser violado. A fração de candidatos avaliados que eram viáveis mede quanto cada método explora a região viável:

| Cenário | AG | PSO | CLONALG | Aleatória |
| --- | ---: | ---: | ---: | ---: |
| I01-curto | 0,89 | 0,75 | 0,66 | 0,77 |
| I02-medio | 0,92 | 0,60 | 0,73 | 0,59 |
| I03-extenso | 0,99 | 0,79 | 0,95 | 0,43 |

**Figuras:**

- `results/figures/p2_convergence.png`: melhor J viável em função do número de avaliações (mediana e intervalo interquartil das 10 sementes), um painel por cenário.
- `results/figures/p2_final_boxplots.png`: distribuição do resultado final de cada método, com as 10 execuções marcadas.

### 2.11 Discussão da Parte 2

- **Os três métodos superam a referência onde o problema é difícil.** No I01 e no I03, o AG e o CLONALG terminam muito abaixo da busca aleatória: no I03, média 0,000 contra 0,038; no I01, 0,077 a 0,090 contra 0,118. O PSO fica entre eles e a referência. No I02, cujo ótimo é fácil de alcançar, os quatro métodos empatam e chegam ao ótimo em poucas centenas de avaliações. Esse cenário mostra o limite inferior do objetivo, mas não discrimina métodos.
- **I01-curto é o cenário mais difícil.** O alvo 4 exige muitas questões dos níveis 4 e 5, mas elas levam de 4 a 7 minutos, e o limite é de 40 minutos para 10 questões. As melhores provas usam exatamente os 40 minutos e chegam a média 3,8. Com K = 10 e quatro tópicos, a melhor divisão possível é 3/3/2/2, que já impõe `E_topicos = 0,1`; então J = 0,065 corresponde a uma média 0,2 abaixo do alvo. O valor 0,065 é o melhor encontrado, não um ótimo provado. O CLONALG foi o mais consistente nesse cenário (4 de 10 execuções em 0,065 e a menor média), seguido pelo AG.
- **AG e CLONALG convergem mais rápido.** Nas curvas do I03, os dois chegam a J = 0 com cerca de 400 avaliações em todas as sementes. O PSO desce mais devagar e só uma execução chega a 0 em 5.000 avaliações.
- **Por que o PSO binário ficou atrás.** Na adaptação binária, cada bit é sorteado de forma independente pela sigmoide da velocidade. Em uma medição no I03, a nova máscara diferia da anterior em cerca de 30 das 80 posições por passo, já depois do reparo, que ainda remove ou acrescenta questões ao acaso. A busca fica mais exploratória e menos capaz de fazer pequenos ajustes finos, que é o que falta no fim da busca. Os operadores do AG (mutação de uma troca) e do CLONALG (hipermutação de poucas trocas para anticorpos bons) fazem exatamente esses ajustes.
- **Tempo de execução.** Com o mesmo número de avaliações, AG, CLONALG e busca aleatória levam de 0,5 a 0,7 s por execução. O PSO leva de 2,5 a 3,5 s, porque atualiza 80 velocidades e sorteia 80 bits por partícula a cada passo. A comparação principal é por avaliações; o tempo é informado como custo adicional.
- **Viabilidade.** O AG tem a maior fração de candidatos viáveis: os filhos herdam questões de pais que já respeitam o tempo. O CLONALG tem fração menor no I01, provavelmente porque a hipermutação de anticorpos de baixa afinidade e os 4 anticorpos novos por ciclo exploram regiões que estouram o tempo; mesmo assim, foi o método que mais vezes chegou ao melhor valor nesse cenário. A busca aleatória gera muitas inviáveis no I03, onde as provas com 20 questões ao acaso tendem a exceder 70 minutos.

---

## Testes automatizados

`python -m unittest discover -s tests -t .` executa 40 testes. Eles verificam as regras próprias do projeto, não o funcionamento interno do scikit-learn:

| Arquivo | O que verifica |
| --- | --- |
| `test_problem.py` | Caso controlado de 8 questões (K = 4, T = 10, alvo 3): ótimo conhecido J = 0; prova com tempo excedido (J = 0,2625, V_tempo = 0,4, F = 4,2625); tópico ausente; máscara vazia; quantidade errada; erros de interface; comparador; **enumeração dos 70 subconjuntos de 4 questões** conferida por um cálculo independente; avaliador sem efeitos colaterais |
| `test_repair_budget.py` | Reparo em 600 máscaras aleatórias dos três cenários; prova válida não é alterada; tempo não é reparado; inicialização reproduzível e não sequencial; orçamento nunca ultrapassado; curva vazia antes do primeiro viável; leitura do banco e cenários inválidos |
| `test_genetic.py`, `test_swarm.py`, `test_immune.py` | Operadores de cada método (cruzamento, mutação, velocidade limitada, posição binária, afinidade, seleção, clonagem, hipermutação), orçamento exato, reprodutibilidade e ótimo do caso controlado |
| `test_train_models.py` | Desempate da seleção e tamanho das cinco grades |
| `test_evaluate.py` | Quatro métricas e ordem da matriz de confusão em um caso calculado à mão |

## Reprodutibilidade, sementes e ambiente

| Uso | Semente |
| --- | --- |
| Divisão treino/teste de Rice | 2026 |
| Cinco folds no treino | 2027 |
| Modelos estocásticos da Parte 1 | 2028 |
| Piloto da Parte 2 | 11 e 12 |
| Comparação final da Parte 2 | 101 a 110, com fluxos derivados por método e cenário |

Ambiente usado para todos os resultados: Windows 10 (64 bits), processador AMD Ryzen 5 5500U, 10 GB de RAM, Python 3.13.13, com as versões de `requirements.txt`. As execuções da Parte 2 foram sequenciais, em um único processo. Os arquivos `results/p1_protocolo_congelado.json` e `results/runs/final/protocol.json` registram versões, parâmetros, pesos, cenários e o equipamento.

Saídas e onde são usadas:

| Arquivo | Conteúdo |
| --- | --- |
| `results/tables/p1_cv_candidates.csv` | 41 configurações, métricas por fold |
| `results/tables/p1_cv_summary.csv` | configuração escolhida por modelo e referência |
| `results/tables/p1_scaling.csv` | ablação de padronização |
| `results/tables/p1_test_metrics.csv`, `p1_test_predictions.csv`, `p1_confusion_matrices.csv` | resultados do teste |
| `results/tables/p1_tree_rules.txt`, `p1_feature_importance.csv` | interpretação |
| `results/runs/final/runs.csv` | uma linha por execução: J, componentes, tempo, IDs da prova na ordem de apresentação |
| `results/runs/final/curves.csv` | melhor J viável a cada 100 avaliações por execução |
| `results/tables/p2_summary.csv` | estatísticas por cenário e método |
| `results/figures/*.png` | todas as figuras citadas neste documento |

## Limitações

- **Rice.** As medidas vêm de um único estudo, com duas variedades cultivadas na Turquia e condições de captura de imagem fixas. Os resultados não devem ser generalizados para outras variedades ou equipamentos. A estimativa do teste vem de uma única divisão 80/20. O desvio entre folds descreve a variação entre partições, mas não é um intervalo de confiança. As diferenças entre os cinco modelos (menos de 0,01 de F1 macro) são pequenas demais para afirmar superioridade sem um teste estatístico, que ficou fora do escopo.
- **Banco de questões.** Dificuldade e tempo são estimativas didáticas da dupla, sem medição com alunos reais. Cada questão tem um único tópico.
- **Formulação.** Os pesos 0,7/0,3, a penalidade ρ = 10 e o deslocamento do alvo (1 ponto por extensão) são escolhas de projeto, mantidas iguais para todos os métodos. Outros pesos mudariam o equilíbrio entre dificuldade e tópicos. A ordem das questões não é otimizada.
- **Cenários.** O I02 tem ótimo de fácil alcance e não diferencia os métodos. Como K e T mudam junto com a extensão, os cenários não isolam o efeito da extensão sozinha. Para o I01, o melhor valor encontrado (0,065) não foi provado ótimo.
- **Parâmetros dos algoritmos.** Foram fixados antes da comparação e não passaram por ajuste fino individual. Outros parâmetros poderiam mudar a posição do PSO, em especial.

## Referências

- Cinar, I.; Koklu, M. Rice (Cammeo and Osmancik). UCI Machine Learning Repository, 2019. DOI: [10.24432/C5MW4Z](https://doi.org/10.24432/C5MW4Z).
- Kennedy, J.; Eberhart, R. C. A discrete binary version of the particle swarm algorithm. *IEEE International Conference on Systems, Man, and Cybernetics*, 1997.
- de Castro, L. N.; Von Zuben, F. J. Learning and optimization using the clonal selection principle. *IEEE Transactions on Evolutionary Computation*, 6(3), 2002.
- Pedregosa, F. et al. Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2011.
- Documentação do scikit-learn sobre prevenção de vazamento de dados: <https://scikit-learn.org/stable/common_pitfalls.html>.

