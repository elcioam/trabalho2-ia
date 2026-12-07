# Trabalho 2 - Inteligência Artificial

Disciplina G05IART0.02 (Inteligência Artificial), UFCI, campus Divinópolis, 2026/2. Prof. Tiago Alves de Oliveira.

Dupla: **Élcio Costa Amorim Neto** e **Kauã Lucas de Jesus Silva**.

O trabalho reúne duas investigações computacionais independentes, implementadas em Python:

| Parte | Tema | Métodos |
| --- | --- | --- |
| 1. Aprendizado supervisionado | Classificação das variedades de arroz da base **Rice (Cammeo and Osmancik), UCI ID 545** | Árvore de Decisão, KNN, SVM, Random Forest e AdaBoost |
| 2. Computação natural | Problema **44. Montagem de prova a partir de banco de questões equilibrando dificuldade e tópicos** | Algoritmo Genético, PSO binário e CLONALG, com busca aleatória como referência |

## Resultados em destaque

- **Parte 1:** os cinco classificadores ficaram entre 0,920 e 0,928 de F1 macro no teste reservado. A SVM linear teve o maior F1 macro na validação cruzada e no teste, mas sem diferença significativa pelo teste de McNemar. Em configurações fixas de KNN e de SVM RBF, a padronização elevou o F1 macro em 0,04 a 0,05.
- **Parte 2:** com 5.000 avaliações por execução, o AG chegou ao ótimo provado das três instâncias em todas as 10 sementes. O CLONALG chegou ao ótimo do I02 e do I03 sempre e ao do I01, a instância mais restrita, em 6 de 10. O PSO binário ficou entre eles e a busca aleatória de referência.

![Matrizes de confusão dos cinco modelos no teste](results/figures/p1_confusion_matrices.png)

![Convergência dos métodos por número de avaliações](results/figures/p2_convergence.png)

Todos os números deste documento vêm dos comandos de [Como reproduzir](#como-reproduzir) e estão salvos em `results/`.

## Sumário

1. [Estrutura e instalação](#estrutura-e-instalação)
2. [Como reproduzir](#como-reproduzir)
3. [Parte 1: classificação de Rice](#parte-1-classificação-de-rice)
4. [Parte 2: montagem de prova](#parte-2-montagem-de-prova-problema-44)
5. [Testes, sementes e ambiente](#testes-sementes-e-ambiente)
6. [Limitações](#limitações)
7. [Referências](#referências)

## Estrutura e instalação

```text
configs/optimization_instances.json   instâncias da Parte 2
data/README.md                        origem, licença, hash e auditoria de Rice
data/optimization/questions.csv       banco com 80 questões
notebooks/eda.ipynb                   análise exploratória (somente treino)
src/supervised/                       carga, partições, validação cruzada e teste
src/optimization/                     formulação, reparo, orçamento, AG, PSO, CLONALG, experimentos e diagnósticos
src/significance.py                   testes de McNemar e de Mann-Whitney sobre os resultados salvos
src/report_figures.py                 figuras usadas no relatório
tests/                                testes das regras do projeto
results/tables/, results/figures/     tabelas e figuras das duas partes (figuras do PDF em results/figures/relatorio/)
results/runs/                         registros de cada execução da Parte 2
reports/relatorio.pdf                 relatório técnico em PDF
```

Requisitos: Python 3.13 e acesso à internet para baixar Rice uma vez. Na raiz do repositório, em PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Em Linux ou macOS, use `.venv/bin/python`. As versões estão fixadas em `requirements.txt`, e todos os caminhos são relativos à raiz. Os algoritmos da Parte 2 usam apenas numpy, sem bibliotecas de meta-heurísticas.

## Como reproduzir

Os comandos abaixo, na ordem, regeneram todos os resultados (sempre com o Python do ambiente virtual):

| Passo | Comando | Saída | Tempo |
| --- | --- | --- | --- |
| **Parte 1** | | | |
| 1. Baixar Rice e conferir o hash | `python -m src.supervised.data` | `data/raw/rice/` | segundos |
| 2. Auditar e reservar o teste | `python -m src.supervised.prepare` | `data/processed/split_manifest.json` | segundos |
| 3. Análise exploratória | `python -m jupyter nbconvert --to notebook --execute --inplace notebooks/eda.ipynb` (ou abrir com `python -m jupyter notebook`) | `results/figures/p1_eda_*.png` | segundos |
| 4. Validação cruzada e congelamento | `python -m src.supervised.train_models` | `results/tables/p1_cv_*.csv`, `p1_scaling.csv`, `results/p1_protocolo_congelado.json` | cerca de 1 min |
| 5. Avaliação única no teste | `python -m src.supervised.evaluate` | `results/tables/p1_test_*.csv` e figuras `p1_*.png` | segundos |
| **Parte 2** | | | |
| 6. Piloto da Parte 2 | `python -m src.optimization.experiment --fase piloto` | `results/runs/piloto/` | cerca de 5 s |
| 7. Comparação final | `python -m src.optimization.experiment --fase final` | `results/runs/final/` | cerca de 2,5 min |
| 8. Tabelas e curvas da Parte 2 | `python -m src.optimization.analyze` | `results/tables/p2_summary.csv`, `results/figures/p2_*.png` | segundos |
| 9. Diagnósticos da Parte 2 | `python -m src.optimization.diagnostics` | `results/tables/p2_diagnostics.csv` | cerca de 3 min |
| **Análises finais e testes** | | | |
| 10. Testes estatísticos | `python -m src.significance` | `results/tables/p1_mcnemar.csv`, `p2_mann_whitney.csv` | cerca de 15 s |
| 11. Figuras do relatório | `python -m src.report_figures` | `results/figures/relatorio/` | segundos |
| 12. Testes | `python -m unittest discover -s tests -t .` | 48 testes | cerca de 2 s |

O passo 1 recusa um arquivo cujo SHA-256 difira do registrado. O passo 5 apenas reajusta as configurações congeladas no passo 4; os passos 8 e 10 só leem arquivos já gerados, e o passo 11 lê os resultados salvos e reajusta a árvore congelada no treino para desenhá-la. O passo 9 repete as execuções finais com as mesmas sementes, apenas observando os métodos, e gera os diagnósticos citados nas discussões: avaliações repetidas do AG (com e sem a regra do filho repetido), posições alteradas, tamanho sorteado e questões removidas no PSO, afinidades e empates do CLONALG.

---

## Parte 1: classificação de Rice

### 1.1 Base de dados

| Campo | Valor |
| --- | --- |
| Fonte | [UCI Machine Learning Repository, ID 545](https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik), DOI [10.24432/C5MW4Z](https://doi.org/10.24432/C5MW4Z) |
| Autoria e licença | Ilkay Cinar e Murat Koklu (2019), CC BY 4.0 |
| Arquivo | `Rice_Cammeo_Osmancik.arff`, SHA-256 `1af97883100c89de2ea2972f7a28d428f4f1c14711a61defc0b0569e9eb65665` |
| Registros | 3.810 grãos: 1.630 Cammeo (42,8%) e 2.180 Osmancik (57,2%) |
| Atributos | 7 medidas extraídas de imagens: `Area`, `Perimeter`, `Major_Axis_Length`, `Minor_Axis_Length`, `Eccentricity`, `Convex_Area`, `Extent` |
| Tarefa | Classificação binária do alvo `Class` |

A base foi apresentada ao professor e autorizada para esta parte do trabalho antes dos experimentos. Ela é real, tabular e de tamanho adequado para validar cinco famílias de modelos com grades de hiperparâmetros. As medidas têm escalas muito diferentes (área em milhares de px², ocupação (`Extent`) entre 0 e 1), o que permite observar o efeito da padronização em KNN e SVM. A auditoria encontrou zero ausentes, infinitos, linhas repetidas ou vetores de medidas repetidos; nenhuma linha foi removida. Detalhes em [data/README.md](data/README.md).

### 1.2 Protocolo de avaliação

1. **Teste reservado antes de qualquer ajuste:** divisão estratificada 80/20 (semente 2026), com 3.048 registros de treino e 762 de teste. Os IDs ficam no manifesto, junto com o hash do ARFF.
2. **Cinco partições (folds) estratificadas no treino** (semente 2027), geradas uma vez e reutilizadas por todos os modelos e ablações.
3. **Pré-processamento dentro do Pipeline:** o `StandardScaler` é ajustado apenas na parte de treino de cada fold, sem vazamento para a validação ou o teste. Não houve imputação nem codificação, pois não há ausentes nem atributos categóricos.
4. **Teste usado uma única vez**, depois de congelar as escolhas.

### 1.3 Análise exploratória (somente treino)

![Distribuição dos atributos por variedade](results/figures/p1_eda_histogramas_por_classe.png)

- **Classes:** um classificador que sempre responde Osmancik teria 57,2% de acurácia, mas F1 macro de apenas 0,364. Por isso a seleção usa F1 macro.
- **Separação:** eixo maior, perímetro, área e área convexa têm distribuições bem deslocadas entre as variedades (medianas do eixo maior: Cammeo 205,5 px e Osmancik 175,6 px), com uma faixa de sobreposição. A excentricidade separa com mais sobreposição, o eixo menor separa pouco e a ocupação quase não separa.
- **Correlações** (`p1_eda_correlacoes.png`): as medidas de tamanho são muito correlacionadas, como área e área convexa (0,999) e perímetro e eixo maior (0,972). As sete entradas foram mantidas, sem seleção de atributos nem PCA.
- **Extremos:** pontos fora dos bigodes dos boxplots (`p1_eda_medidas_por_variedade.png`) são grãos plausíveis e permanecem nos dados.

### 1.4 Modelos e grades

Os modelos estocásticos usam semente 2028.

| Modelo | Escala | Grade | Configurações |
| --- | --- | --- | ---: |
| Árvore de Decisão | não | `max_depth` ∈ {3, 5, sem limite}; `min_samples_leaf` ∈ {1, 5}; `criterion` ∈ {gini, entropy} | 12 |
| KNN | sim | `n_neighbors` ∈ {3, 5, 11}; `weights` ∈ {uniform, distance} | 6 |
| SVM | sim | linear com `C` ∈ {0,1; 1; 10}; RBF com `C` ∈ {0,1; 1; 10} e `gamma` ∈ {scale, 0,1} | 9 |
| Random Forest | não | `n_estimators` ∈ {100, 200}; `max_depth` ∈ {sem limite, 8}; `min_samples_leaf` ∈ {1, 3} | 8 |
| AdaBoost | não | `n_estimators` ∈ {50, 100, 200}; `learning_rate` ∈ {0,5; 1,0}; base: árvore de profundidade 1 | 6 |

São **41 configurações**, 205 ajustes de validação e 5 reajustes finais. Os modelos de árvore comparam um atributo com um limiar, então a escala não altera suas divisões. A Random Forest treina árvores em amostras bootstrap com sorteio de atributos e faz a média das probabilidades previstas pelas árvores. O AdaBoost treina tocos de decisão em sequência, aumentando o peso dos exemplos errados.

**Critério de seleção, fixado antes dos experimentos:** maior F1 macro médio nas partições; empate em até 1e-6 decidido pelo menor desvio-padrão e, depois, pela ordem da grade. Uma referência de classe majoritária foi avaliada nos mesmos folds só para contexto.

### 1.5 Validação cruzada (treino)

Média ± desvio-padrão nas cinco partições da configuração escolhida (`p1_cv_summary.csv`; todas as configurações em `p1_cv_candidates.csv`). Nesta parte, o desvio-padrão é o populacional, calculado sobre os cinco folds como no scikit-learn:

| Modelo | Configuração escolhida | Acurácia | Precisão macro | Revocação macro | F1 macro |
| --- | --- | ---: | ---: | ---: | ---: |
| Árvore de Decisão | entropy, `max_depth=3`, `min_samples_leaf=5` | 0,9272 ± 0,0079 | 0,9252 | 0,9267 | 0,9258 ± 0,0080 |
| KNN | `k=11`, uniform | 0,9255 ± 0,0079 | 0,9248 | 0,9235 | 0,9239 ± 0,0080 |
| **SVM** | **linear, `C=1`** | **0,9314 ± 0,0057** | **0,9306** | **0,9300** | **0,9300 ± 0,0058** |
| Random Forest | 100 árvores, `max_depth=8`, `min_samples_leaf=1` | 0,9249 ± 0,0092 | 0,9236 | 0,9232 | 0,9232 ± 0,0094 |
| AdaBoost | 200 estimadores, `learning_rate=0,5` | 0,9275 ± 0,0077 | 0,9259 | 0,9267 | 0,9261 ± 0,0077 |
| Referência: classe majoritária | — | 0,5722 | 0,2861 | 0,5000 | 0,3639 |

- As cinco famílias ficam entre 0,923 e 0,930 de F1 macro, com diferenças (até 0,007) da ordem do desvio-padrão entre partições (0,006 a 0,009).
- **Árvore:** as rasas (profundidade 3) foram as melhores; sem limite de profundidade, o F1 caiu para 0,884 a 0,901, com o maior desvio entre partições, sinal de sobreajuste.
- **KNN:** o F1 cresce com o número de vizinhos (com pesos uniformes, k=3: 0,908; k=5: 0,918; k=11: 0,924), porque mais vizinhos suavizam a fronteira na região de sobreposição.
- **SVM:** todas as nove configurações ficaram entre 0,927 e 0,930; o kernel linear basta.
- **Escolhas quase empatadas:** em todas as famílias, a primeira e a segunda configuração diferem cerca de 0,0003 de F1 macro. Várias escolhas ficaram na borda da grade (k = 11, profundidade 3 na árvore, 200 estimadores e taxa 0,5 no AdaBoost), então valores fora da grade poderiam ser um pouco melhores.

### 1.6 Efeito da padronização

A comparação foi definida antes da seleção, com configurações intermediárias e fixas (KNN com k = 5; SVM RBF com C = 1). Com as mesmas partições, a única diferença em cada par é o `StandardScaler` (`p1_scaling.csv`):

| Modelo | Sem padronização (F1 macro) | Com padronização (F1 macro) | Diferença |
| --- | ---: | ---: | ---: |
| KNN (k=5, uniform) | 0,8808 ± 0,0130 | 0,9182 ± 0,0056 | +0,037 |
| SVM RBF (C=1, gamma=scale) | 0,8787 ± 0,0071 | 0,9275 ± 0,0064 | +0,049 |

Sem padronização, a distância é dominada por `Area` e `Convex_Area` (milhares de px²), e atributos abaixo de 1, como a excentricidade e a ocupação, quase não contribuem. Padronizar coloca todos na mesma escala, melhora os dois métodos e reduz o desvio entre partições do KNN (de 0,0130 para 0,0056).

### 1.7 Interpretação da árvore

![Árvore de decisão escolhida](results/figures/p1_tree.png)

A árvore escolhida tem profundidade 3. A primeira divisão é `Major_Axis_Length <= 190,641`: de um lado ficam 1.703 grãos (1.616 Osmancik), do outro 1.345 (1.217 Cammeo). As divisões seguintes só refinam a pureza dos nós, pois **todas as folhas de cada lado preveem a mesma classe**. A regra efetiva é uma só: grão com eixo maior acima de cerca de 190,6 px é Cammeo.

A importância de atributos (`p1_feature_importance.png`) confirma isso: o eixo maior concentra 0,93 na árvore e 0,74 no AdaBoost. A Random Forest divide a importância entre perímetro, eixo maior, área convexa e área, que são medidas intercambiáveis. A importância descreve o uso dos atributos pelo modelo, não uma relação causal.

### 1.8 Teste reservado

Antes do teste, as cinco configurações, o critério, os hashes, as sementes e as versões foram gravados em `results/p1_protocolo_congelado.json`. Cada configuração foi reajustada no treino completo e avaliada uma única vez nos 762 registros de teste (`p1_test_metrics.csv`; predições em `p1_test_predictions.csv`):

| Modelo | Acurácia | Precisão macro | Revocação macro | F1 macro |
| --- | ---: | ---: | ---: | ---: |
| Árvore de Decisão | 0,9213 | 0,9184 | 0,9219 | 0,9199 |
| KNN | 0,9252 | 0,9247 | 0,9223 | 0,9234 |
| **SVM** | **0,9291** | **0,9282** | **0,9269** | **0,9275** |
| Random Forest | 0,9239 | 0,9232 | 0,9211 | 0,9221 |
| AdaBoost | 0,9239 | 0,9228 | 0,9215 | 0,9221 |

As matrizes de confusão estão na figura do início deste documento (contagens em `p1_confusion_matrices.csv`).

### 1.9 Discussão da Parte 1

- **Melhor modelo:** a SVM linear foi preferida pela validação (0,9300) e teve o maior F1 macro no teste (0,9275). Nada foi reajustado depois do teste.
- **Validação e teste coerentes:** as quedas de F1 macro do CV para o teste ficaram entre 0,000 e 0,006. A média de validação do melhor candidato tende a ser levemente otimista, pois ele foi escolhido entre vários; o teste é a estimativa independente.
- **Métodos de conjunto (ensembles) versus árvore:** no teste, Random Forest e AdaBoost (0,9221) superaram a árvore (0,9199) por 0,002, cerca de dois grãos em 762; na validação, a ordem foi outra. A diferença está dentro da variação esperada, e os métodos de conjunto custam mais (100 a 200 estimadores contra uma árvore de 15 nós). A árvore tem a vantagem de ser explicável por uma única regra.
- **Tipos de erro:** a árvore erra mais Osmancik como Cammeo (36 contra 24). Os demais modelos erram mais Cammeo, a classe minoritária (25 a 27 Osmancik previstos como Cammeo contra 29 a 32 Cammeo previstos como Osmancik).
- **Significância:** pelo teste exato de McNemar sobre as predições do teste (`python -m src.significance`, tabela `p1_mcnemar.csv`), nenhuma diferença entre pares de modelos é significativa: SVM contra árvore teve 11 grãos acertados só pela SVM e 5 só pela árvore (p = 0,21); os métodos de conjunto contra a árvore, p ≥ 0,80.
- **Desbalanceamento:** a proporção 43/57 é moderada. Precisão e revocação macro ficaram próximas em todos os modelos, sem sacrificar uma classe.

---

## Parte 2: montagem de prova (problema 44)

### 2.1 Problema, banco e instâncias

**44. Montagem de prova a partir de banco de questões equilibrando dificuldade e tópicos.** Escolher exatamente K questões de um banco para que a dificuldade média fique próxima de um alvo e a distribuição de tópicos fique próxima da desejada, respeitando o tempo máximo e a cobertura mínima de cada tópico.

**Banco** (`data/optimization/questions.csv`): 80 questões de fundamentos de Python, elaboradas para este trabalho, nos tópicos variáveis, controle de fluxo, funções e coleções. São 20 por tópico e 4 por nível de dificuldade em cada tópico. A dificuldade vai de 1 (reconhecimento direto) a 5 (raciocínio ou depuração com várias etapas). O tempo estimado acompanha de perto a dificuldade (correlação 0,97; 1 min no nível 1 e 6 a 7 min no nível 5), e nenhuma questão leva menos minutos que o seu nível. Dificuldade e tempo são estimativas didáticas, sem calibração com alunos.

**Entradas da prova:** número de questões K, dificuldade base D_base (1 a 5), tempo máximo T (minutos) e extensão do conteúdo e (0 = curto, 1 = extenso). O alvo é calculado **uma vez, antes da busca**: `D_alvo = clip(D_base + (1 − 2e), 1, 5)`. Conteúdo extenso leva a uma prova mais tranquila; conteúdo curto permite uma prova mais difícil.

**Instâncias** (`configs/optimization_instances.json`): banco completo, quatro tópicos com 25% desejados para cada um, ao menos uma questão por tópico e `D_base = 3`.

| Instância | K | T (min) | e | D_alvo |
| --- | ---: | ---: | ---: | ---: |
| I01-curto | 10 | 40 | 0 | 4 |
| I02-medio | 15 | 55 | 0,5 | 3 |
| I03-extenso | 20 | 70 | 1 | 2 |

### 2.2 Formulação

**Representação:** `x_i ∈ {0, 1}` indica se a questão i entra na prova; cada candidata é uma máscara de 80 posições. A ordem de apresentação é uma permutação reproduzível gerada só na saída; ela não altera o custo, porque tempo, dificuldade e tópicos dependem apenas do conjunto.

```text
n(x)       = Σ x_i                    tempo(x) = Σ t_i · x_i
q_k(x)     = Σ x_i · [c_i = k]        d_media(x) = Σ d_i · x_i / n(x)

E_dificuldade = |d_media(x) − D_alvo| / 4
E_topicos     = 0,5 · Σ_k |q_k(x)/n(x) − p_k|
J(x)          = 0,7 · E_dificuldade + 0,3 · E_topicos          objetivo original, J ∈ [0, 1]
```

**Restrições:** `n(x) = K`, `tempo(x) ≤ T` e `q_k(x) ≥ 1` para cada tópico. Cada violação é normalizada e somada na penalidade:

```text
P(x) = |n(x) − K| / K  +  max(0, tempo(x) − T) / T  +  Σ_k max(0, 1 − q_k(x)) / 4
F(x) = J(x) + 10 · P(x)                                         custo de busca
```

**Comparador comum:** toda solução viável vence qualquer inviável; entre viáveis vence o menor J; entre inviáveis, o menor F. O valor reportado é sempre o J da melhor prova **viável**.

**Decisões de formulação:**

- As violações são penalizadas igualmente nos três métodos, e o tempo não é corrigido pelo reparo: uma prova acima de T continua inviável. Como o reparo sempre corrige a quantidade e a cobertura, na prática a penalidade só aparece por excesso de tempo; os outros dois termos protegem o avaliador contra candidatos não reparados.
- A máscara indica quais questões entram; a aleatoriedade vem da amostragem sobre o banco inteiro e dos operadores, nunca das primeiras linhas do banco.
- O alvo e a dificuldade das questões nunca mudam durante a busca. Os métodos, inclusive o CLONALG, apenas aproximam a média do alvo.

### 2.3 Componentes comuns

- **Avaliador determinístico** (`problem.py`): a mesma máscara sempre produz o mesmo J, P, F e viabilidade.
- **Reparo estrutural** (`repair.py`): remove ou acrescenta questões ao acaso até chegar a K, preservando o mínimo de cada tópico, e troca questões para cobrir tópicos faltantes. Não consulta J nem F e sempre termina.
- **Inicialização:** K questões sorteadas do banco inteiro, sem reposição, seguidas do reparo.
- **Orçamento** (`evaluation.py`): toda avaliação conta, inclusive população inicial, filhos, novas posições, clones e renovação, sem cache. A execução para exatamente no limite e guarda o melhor viável e o histórico do melhor J; antes do primeiro viável, a curva fica vazia, nunca zero.

### 2.4 Algoritmos

**Algoritmo Genético** (`genetic.py`)

| Componente | Escolha |
| --- | --- |
| População | 40 máscaras aleatórias |
| Seleção | torneio de tamanho 3 com o comparador comum |
| Cruzamento | uniforme, probabilidade 0,8 (sem cruzamento, o filho copia o primeiro pai) |
| Mutação | probabilidade 0,2: troca uma questão escolhida por uma não escolhida |
| Filho repetido | se, após o reparo, o filho for idêntico a um dos pais, recebe uma troca extra, para não repetir a avaliação de um dos pais |
| Substituição | geracional com elitismo de 2 indivíduos, seguida do reparo comum |

**PSO binário** (`swarm.py`), adaptado de Kennedy e Eberhart (1997), com o peso de inércia de Shi e Eberhart (1998): cada partícula tem posição binária, velocidade real por questão, melhor posição própria (pbest) e acesso à melhor posição coletiva (gbest).

```text
v ← 0,7·v + 1,5·r1·(pbest − x) + 1,5·r2·(gbest − x),   v limitado a [−4, 4]
x_i ← 1 com probabilidade 1 / (1 + e^(−v_i)),           sorteio independente por bit
x ← reparo(x)
```

São 40 partículas com velocidade inicial em U(−1, 1). A posição guardada é a máscara efetivamente avaliada, depois do reparo. O limite de velocidade é um controle do algoritmo e não se relaciona com o limite de tempo da prova.

**CLONALG** (`immune.py`), adaptado de de Castro e Von Zuben (2002):

| Componente | Escolha |
| --- | --- |
| População | 40 anticorpos aleatórios |
| Afinidade | `A = 1 / (1 + F)`; para viáveis, F = J |
| Seleção e clonagem | os 10 melhores pelo comparador comum, 5 clones cada (número constante, simplificação do original, que clona proporcionalmente à afinidade); os pais são preservados |
| Hipermutação | `h = max(1, ⌈h_max · (1 − a)⌉)` trocas, com `h_max = max(2, ⌊K/3⌋)` e `a` a afinidade normalizada pela posição entre os 10 selecionados (1 para o melhor, 0 para o pior): o melhor recebe 1 troca e o pior, h_max |
| Renovação | ficam os 36 melhores entre pais e clones e entram 4 anticorpos novos |

A afinidade é normalizada pela posição porque as afinidades dos 10 selecionados ficam acima de 0,79 e, na maioria dos ciclos, são iguais. Sem a normalização, a intensidade seria praticamente a mesma para todos os anticorpos selecionados. Quando os 10 empatam (52% dos ciclos no I01, 67% no I03 e 92% no I02), a intensidade passa a ser uma escala fixa de 1 a h_max trocas, atribuída pela posição na população.

**Busca aleatória** (`experiment.py`): sorteia máscaras com o mesmo reparo e avaliador até esgotar o orçamento. Serve de referência.

### 2.5 Protocolo experimental

| Item | Definição |
| --- | --- |
| Execuções | 4 métodos × 3 instâncias × 10 sementes (101 a 110) = 120 execuções |
| Orçamento | 5.000 avaliações por execução, iguais para todos |
| Fluxos aleatórios | um fluxo por semente, método e instância, derivado por `numpy.random.SeedSequence` |
| Execução | sequencial, alternando a ordem dos métodos entre sementes |
| Curvas | melhor J viável a cada 100 avaliações |
| Conferência | `check_runs` confirma o orçamento exato e reavalia cada melhor prova |

**Piloto** (sementes 11 e 12, 500 avaliações, `results/runs/piloto/`): rodou sem erros e mostrou que a busca aleatória já atingia o ótimo do I02 (J = 0,015) em uma das duas sementes. As instâncias e os parâmetros foram mantidos sem alteração para a rodada final; o I02 ficou como controle de instância fácil.

**Correções e repetição da comparação.** Uma primeira rodada completa revelou dois defeitos, corrigidos antes dos resultados abaixo: no AG, filhos idênticos a um dos pais eram reavaliados (com as dez sementes finais, de 70% a 81% das avaliações no I01 repetiam provas já vistas); no CLONALG, a intensidade calculada com a afinidade bruta resultava praticamente sempre em uma troca. Uma questão duplicada do banco (VAR07) foi substituída sem alterar dificuldade, tempo ou tópico. O piloto e a comparação final foram repetidos com as mesmas sementes, orçamento e parâmetros; o PSO e a busca aleatória não mudaram.

**Ótimos exatos das instâncias.** Os três ótimos foram provados a partir do banco, sem depender dos algoritmos:

- **I02 (0,015):** com K = 15, as cotas de 25% (3,75 por tópico) não são inteiras. A melhor divisão possível, 4/4/4/3, dá `E_topicos = 0,05`, logo `J ≥ 0,3 × 0,05 = 0,015`, e existem provas viáveis com média exatamente 3.
- **I03 (0):** 20 questões permitem 5 por tópico e média exatamente 2 dentro de 70 minutos.
- **I01 (0,065):** com K = 10, a melhor divisão de tópicos é 3/3/2/2 (`E_topicos = 0,1`). No banco, toda questão leva pelo menos tantos minutos quanto o seu nível, e só 6 questões de nível 4 (nenhuma de nível 5) levam exatamente o seu nível em minutos. Com 40 minutos, uma soma de dificuldades de 39 ou mais exigiria no máximo uma questão com tempo acima do nível, e mesmo assim a soma máxima seria 5 + 6 × 4 + 3 × 3 = 38. Logo a média é no máximo 3,8, e `J ≥ 0,7 × 0,2/4 + 0,3 × 0,1 = 0,065`. Uma verificação exata por programação dinâmica sobre as 80 questões, incluída nos testes (`test_i01_optimum_bound`), confirmou a soma máxima de 38.

### 2.6 Resultados

Melhor J viável ao final das 5.000 avaliações nas 10 sementes. Todas as 120 execuções encontraram prova viável (`p2_summary.csv`; uma linha por execução em `results/runs/final/runs.csv`). Nesta parte, o desvio-padrão é amostral. As avaliações até o ótimo são lidas na grade de 100 em 100 e consideram só as execuções que o atingiram.

**I01-curto** (K = 10, T = 40 min, alvo 4; ótimo 0,065):

| Método | Melhor J | Média ± desvio | Mediana (IQR) | No ótimo | Avaliações até o ótimo (mediana) | Tempo médio (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **AG** | **0,0650** | **0,0650 ± 0,0000** | 0,0650 (0,0000) | **10/10** | 2.100 | 0,88 |
| PSO binário | 0,0825 | 0,1043 ± 0,0111 | 0,1000 (0,0150) | 0/10 | — | 3,18 |
| CLONALG | 0,0650 | 0,0738 ± 0,0124 | 0,0650 (0,0175) | 6/10 | 2.250 | 0,68 |
| Busca aleatória | 0,1150 | 0,1183 ± 0,0043 | 0,1175 (0,0000) | 0/10 | — | 0,50 |

**I02-medio** (K = 15, T = 55 min, alvo 3; ótimo 0,015): os quatro métodos chegaram ao ótimo nas 10 execuções (média 0,0150 ± 0,0000). Mediana de avaliações até o ótimo: AG 100, CLONALG 100, busca aleatória 150 e PSO 400. Tempos médios: 0,91 s, 0,83 s, 0,48 s e 2,71 s.

**I03-extenso** (K = 20, T = 70 min, alvo 2; ótimo 0):

| Método | Melhor J | Média ± desvio | Mediana (IQR) | No ótimo | Avaliações até o ótimo (mediana) | Tempo médio (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **AG** | **0,0000** | **0,0000 ± 0,0000** | 0,0000 (0,0000) | **10/10** | 400 | 0,87 |
| PSO binário | 0,0000 | 0,0119 ± 0,0053 | 0,0150 (0,0063) | 1/10 | 900 | 2,34 |
| **CLONALG** | **0,0000** | **0,0000 ± 0,0000** | 0,0000 (0,0000) | **10/10** | 550 | 0,87 |
| Busca aleatória | 0,0300 | 0,0380 ± 0,0066 | 0,0388 (0,0088) | 0/10 | — | 0,46 |

![Distribuição do resultado final por método](results/figures/p2_final_boxplots.png)

**Viabilidade:** todas as execuções acharam a primeira prova viável até a 8ª avaliação, pois o reparo já garante quantidade e cobertura. A fração de candidatos viáveis avaliados foi:

| Instância | AG | PSO | CLONALG | Aleatória |
| --- | ---: | ---: | ---: | ---: |
| I01-curto | 0,77 | 0,75 | 0,67 | 0,77 |
| I02-medio | 0,77 | 0,60 | 0,66 | 0,59 |
| I03-extenso | 0,99 | 0,79 | 0,95 | 0,43 |

**Exemplos de provas ótimas** (IDs na ordem de apresentação):

| Instância | Execução | J | Questões | Dificuldade média | Tempo | Tópicos (var/ctl/fun/col) |
| --- | --- | ---: | --- | ---: | ---: | --- |
| I01-curto | AG, semente 101 | 0,065 | VAR14, COL18, FUN09, VAR19, CTL13, FUN19, VAR04, CTL04, CTL14, COL14 | 3,8 (alvo 4) | 40 de 40 min | 3/3/2/2 |
| I03-extenso | AG, semente 101 | 0,000 | CTL13, FUN02, COL05, FUN06, FUN01, CTL18, CTL16, CTL11, COL13, CTL12, COL12, VAR11, VAR01, VAR19, COL16, FUN07, VAR02, FUN12, VAR06, COL17 | 2,0 (alvo 2) | 44 de 70 min | 5/5/5/5 |

A prova ótima do I01 usa oito questões de nível 4 e duas de nível 3 e ocupa exatamente os 40 minutos: é o limite de dificuldade que o tempo permite.

### 2.7 Discussão da Parte 2

- **Ganho sobre a referência:** no I01 e no I03, AG e CLONALG terminam bem abaixo da busca aleatória (I03: 0,000 contra 0,038; I01: 0,065 e 0,074 contra 0,118), e o PSO fica entre eles e a referência. O I02 tem ótimo fácil de alcançar e não diferencia os métodos.
- **I01 é a instância que separa os métodos:** o alvo 4 exige questões de nível 4 e 5, que levam de 4 a 7 minutos, e o limite de 40 minutos impede chegar à média 4. O AG encontrou o ótimo provado nas 10 sementes; o CLONALG, em 6; o PSO e a busca aleatória, em nenhuma.
- **AG e CLONALG:** os dois fazem ajustes locais de poucas trocas, que é o necessário perto do ótimo. No I01, o AG foi mais consistente: a recombinação junta partes de provas boas diferentes, e a regra de filho repetido evita reavaliar os pais: nas execuções finais, em média só 1,0% (I02) a 4,5% (I01) das avaliações do AG repetiram uma prova já vista (de 0,3% a 7,4% por execução). Nenhuma ablação isola o efeito de cada componente. O CLONALG concentra a busca nos 10 melhores anticorpos e, fora do ótimo, terminou em J = 0,0825 em três execuções e em 0,100 em uma.
- **Por que o PSO ficou atrás:** cada bit é sorteado de forma independente pela sigmoide. Nas dez execuções finais no I03, a nova máscara de uma partícula diferiu da anterior em média em 31 das 80 posições por passo, já após o reparo, em parte porque o sorteio produz cerca de 39 questões e o reparo descarta ao acaso as excedentes. A busca fica exploratória e não faz os ajustes finos de poucas trocas.
- **Tempo:** AG e CLONALG levam de 0,7 a 0,9 s por execução; a busca aleatória, cerca de 0,5 s; o PSO, de 2,3 a 3,2 s, quase todo no reparo: a máscara sorteada tem em média 39 questões, e o reparo remove de 19 a 29 delas até chegar a K. A comparação principal é por avaliações.
- **Viabilidade:** a fração de candidatos viáveis mede o quanto cada método explora regiões que respeitam o tempo, não a qualidade. No I03, AG e CLONALG avaliam quase só provas viáveis. No I01, todos ficam entre 0,67 e 0,77: na busca aleatória, isso reflete o tempo médio de dez questões (cerca de 36 minutos); em AG e CLONALG, as boas provas usam quase todos os 40 minutos, e trocar uma questão por outra mais longa estoura o limite.
- **Testes estatísticos** (`python -m src.significance`, tabela `p2_mann_whitney.csv`): pelo teste de Mann-Whitney unilateral, com valor-p exato condicional aos empates, AG, CLONALG e PSO têm J menor que a busca aleatória no I01 (p ≤ 0,001); a vantagem do AG sobre o CLONALG é mais fraca (p = 0,043; 0,087 bilateral). No I03, AG e CLONALG empatam e superam o PSO e a busca aleatória (p < 0,001).

---

## Testes, sementes e ambiente

`python -m unittest discover -s tests -t .` executa 48 testes das regras do projeto:

| Arquivo | O que verifica |
| --- | --- |
| `test_problem.py` | Caso controlado de 8 questões com ótimo conhecido (J = 0), tempo excedido (J = 0,2625, F = 4,2625), tópico ausente, máscara vazia, quantidade errada e enumeração dos 70 subconjuntos de 4 questões contra um cálculo independente |
| `test_repair_budget.py` | Reparo em 600 máscaras aleatórias, prova válida inalterada, tempo não reparado, orçamento nunca ultrapassado, curva vazia antes do primeiro viável e limite exato do ótimo do I01 por programação dinâmica |
| `test_genetic.py`, `test_swarm.py`, `test_immune.py` | Operadores de cada método (inclusive o filho repetido do AG e a intensidade da hipermutação), orçamento exato, reprodutibilidade e ótimo do caso controlado |
| `test_significance.py` | McNemar exato e Mann-Whitney exato em casos calculados à mão |
| `test_experiment.py` | Orçamento exato da busca aleatória e um fluxo aleatório distinto para cada combinação de semente, método e instância |
| `test_train_models.py`, `test_evaluate.py` | Desempate da seleção, tamanho das grades, quatro métricas e ordem da matriz de confusão num caso calculado à mão |

| Uso | Semente |
| --- | --- |
| Divisão treino/teste, partições e modelos da Parte 1 | 2026, 2027 e 2028 |
| Piloto da Parte 2 | 11 e 12 |
| Comparação final da Parte 2 | 101 a 110, com fluxos derivados por método e instância |

Ambiente dos resultados: Windows 10 (64 bits), AMD Ryzen 5 5500U, 12 GB de RAM, Python 3.13.13, execução sequencial em um processo. Versões, parâmetros, pesos e plataforma estão registrados em `results/p1_protocolo_congelado.json` e `results/runs/final/protocol.json`.

## Limitações

- **Rice:** um único estudo, com duas variedades e condições de captura fixas; o teste vem de uma única divisão 80/20. As diferenças entre os cinco modelos (menos de 0,01 de F1 macro) não foram significativas pelo teste de McNemar, e algumas escolhas ficaram na borda das grades.
- **Protocolo da Parte 1:** o protocolo congelado e os resultados do teste foram registrados no mesmo commit; a ordem (validação, congelamento e só então teste) é garantida pelo código, que só lê o teste em `evaluate.py`.
- **Banco de questões:** dificuldade e tempo são estimativas didáticas, sem medição com alunos, e cada questão tem um único tópico. O tempo acompanha de perto a dificuldade (correlação 0,97), o que torna o limite de tempo quase um teto para a dificuldade média.
- **Formulação:** os pesos 0,7/0,3, a penalidade 10 e o deslocamento do alvo são escolhas de projeto, iguais para todos os métodos. A ordem das questões não é otimizada, e na prática só a violação de tempo é penalizada, porque o reparo corrige quantidade e cobertura.
- **Instâncias:** o I02 não diferencia os métodos, e no I03 AG e CLONALG chegam ao ótimo em até 800 avaliações. Como K e T mudam junto com a extensão do conteúdo, as instâncias não isolam o efeito da extensão.
- **Parâmetros e correções:** os parâmetros foram fixados antes da comparação, sem ajuste fino por método; outros valores poderiam mudar a posição do PSO. As correções do AG e do CLONALG foram feitas após uma primeira rodada completa, e o PSO não recebeu revisão equivalente; parte da diferença entre os métodos pode refletir esse esforço desigual.

## Referências

- Cinar, I.; Koklu, M. Rice (Cammeo and Osmancik). UCI Machine Learning Repository, 2019. DOI: [10.24432/C5MW4Z](https://doi.org/10.24432/C5MW4Z).
- Kennedy, J.; Eberhart, R. C. A discrete binary version of the particle swarm algorithm. *IEEE International Conference on Systems, Man, and Cybernetics*, 1997.
- Shi, Y.; Eberhart, R. A modified particle swarm optimizer. *IEEE International Conference on Evolutionary Computation*, 1998.
- de Castro, L. N.; Von Zuben, F. J. Learning and optimization using the clonal selection principle. *IEEE Transactions on Evolutionary Computation*, 6(3), 2002.
- Pedregosa, F. et al. Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2011.
- Breiman, L. Random forests. *Machine Learning*, 45(1), 2001.
- Freund, Y.; Schapire, R. E. A decision-theoretic generalization of on-line learning and an application to boosting. *Journal of Computer and System Sciences*, 55(1), 1997.
- McNemar, Q. Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 1947.
- Mann, H. B.; Whitney, D. R. On a test of whether one of two random variables is stochastically larger than the other. *Annals of Mathematical Statistics*, 18(1), 1947.
- Deb, K. An efficient constraint handling method for genetic algorithms. *Computer Methods in Applied Mechanics and Engineering*, 186(2–4), 2000.

A lista completa de referências está no relatório técnico, em [reports/relatorio.pdf](reports/relatorio.pdf).
