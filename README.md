# Trabalho 2 - Inteligência Artificial

Planejamento de desenvolvimento em Python para Elcio e Kauã, referente à disciplina G05IART0.02, CEFET-MG, 2026/2.

**Entrega prevista no enunciado: 03/12/2026.** O trabalho vale 20 pontos: Parte 1, 8 pontos; Parte 2, 8 pontos; comparação, documentação e entrega, 4 pontos.

## Situação em 18/11/2026

A Parte 1 já tem carga e auditoria de Rice, análise exploratória e preparação da validação cruzada. O manifesto local registra a divisão estratificada de 3.048 amostras de treino e 762 de teste. O [guia dos dados](data/README.md) explica como reproduzir a preparação. O [notebook de análise exploratória](notebooks/eda.ipynb) usa o conjunto de treino.

Decisões da dupla:

- Linguagem: Python.
- Base da Parte 1: **Rice (Cammeo and Osmancik), UCI ID 545**, escolhida pela dupla em 12/11/2026.
- Desenvolvimento cooperativo e equilibrado, com revisão cruzada e compreensão das duas partes por ambos.
- Problema da Parte 2: **44. Montagem de prova a partir de banco de questões equilibrando dificuldade e tópicos.**
- Entradas pedagógicas: número de questões, dificuldade geral desejada, tempo máximo e extensão do conteúdo.
- Relação desejada: conteúdo mais extenso leva a uma prova mais tranquila; conteúdo curto permite uma prova mais difícil.
- AG, PSO binário e CLONALG serão implementados pela dupla, usando um avaliador comum.

**Planejamento da Parte 1 consolidado para Rice:** classificação das variedades Cammeo e Osmancik a partir das sete medidas dos grãos. A seleção da base está concluída. A escolha precisa ser apresentada ao professor antes dos experimentos definitivos; essa apresentação ainda não foi informada. A ficha inicial de origem e o procedimento de obtenção estão em [Dados da Parte 1](data/README.md).

## Plano consolidado da Parte 1

| Item | Definição para implementação |
| --- | --- |
| Tarefa | Classificação binária: Cammeo ou Osmancik |
| Dados | Sete atributos numéricos; preservar o arquivo original e auditar antes de modelar |
| Partição | 80% treino e 20% teste estratificados; adaptar por grupos se a auditoria indicar dependências |
| Validação | Cinco folds comuns no treino; ajuste de transformações dentro de Pipeline |
| Modelos | Árvore de Decisão, KNN, SVM, Random Forest e AdaBoost |
| Seleção | F1 macro na validação; acurácia, precisão macro e revocação macro também reportadas |
| Ajuste planejado | 41 configurações, 205 ajustes de validação e cinco refits, além das verificações de escala |
| Teste | Um lote final com os cinco modelos escolhidos somente pelo treino |
| Divisão | Elcio conduz EDA, Árvore e Random Forest; Kauã conduz carga, pipelines, KNN, SVM e AdaBoost; revisão cruzada |

A próxima etapa é integrar os cinco modelos ao protocolo comum. A apresentação da base ao professor precede os experimentos definitivos.

## Proposta técnica resumida da Parte 2

**Problema oficial:** 44. Montagem de prova a partir de banco de questões equilibrando dificuldade e tópicos. O objetivo oficial é minimizar desvio de dificuldade/tópicos.

**Instâncias propostas:** um banco didático revisado de aproximadamente 80 questões de fundamentos de programação, quatro tópicos e três cenários fixos: 10, 15 e 20 questões, com limites de tempo e extensão de conteúdo previamente definidos. Um caso separado de oito questões permitirá conferir o avaliador por enumeração. Os números são propostas, ainda sem dados ou resultados.

**Variáveis e representação:** máscara binária de inclusão de questões e uma ordem de apresentação. A máscara identifica o subconjunto; a aleatoriedade vem da amostragem e dos operadores. A ordem será uma permutação reproduzível das questões selecionadas e não alterará o custo na simplificação proposta.

**Função objetivo proposta:** minimizar uma soma normalizada do desvio entre a dificuldade média e o alvo fixo e do desvio da distribuição de tópicos. Penalidades por violações ficam separadas do objetivo original. Quantidade exata, cobertura mínima dos tópicos e tempo máximo definem viabilidade.

**Operadores preliminares:** AG com torneio, cruzamento uniforme, mutação por troca e reparo; PSO binário com velocidade, sigmoide, amostragem e reparo de quantidade/cobertura; CLONALG com afinidade derivada do mesmo custo, clonagem por qualidade e hipermutação por substituição de questões. Nenhum método modifica a dificuldade cadastrada das questões nem o alvo da instância.

**Comparação:** três métodos, três cenários, dez sementes por combinação, orçamento inicial proposto de 5.000 avaliações por execução. Uma referência aleatória será medida separadamente. Pesos, orçamento, cenários e parâmetros serão congelados antes da comparação final.

Esta seção é a proposta a apresentar no acompanhamento com o professor; não registra aprovação já obtida.

## Próximas ações e pendências

1. Apresentarem a escolha de Rice e a proposta do problema 44 ao professor.
2. Integrar os cinco classificadores às partições e ao pré-processamento da Parte 1.
3. Confirmarem a interpretação de máscara/ordem e da observação sobre o CLONALG na Parte 2.
4. Confirmarem quais limites devem receber penalização. Elcio informou que não recorda o sentido exato da anotação feita em aula.
5. Ajustarem o esforço estimado à disponibilidade real da dupla.

O código futuro deverá ser simples, consistente, explicado por comentários técnicos úteis e compreendido pelos dois integrantes. Referências, dados e contribuições devem ser registrados com precisão. O plano não prevê textos de conversa no código, dependências sem função, resultados inventados ou afirmações de autoria sem fundamento.

## Estrutura futura

As pastas abaixo descrevem a arquitetura planejada ao final do trabalho.

```text
trabalho2-ia/
  README.md
  requirements.txt
  configs/                    # configurações e protocolo congelado
  data/
    README.md                 # origem, licença, obtenção e versões
    raw/                      # dados originais, conforme licença
    processed/                # partições e dados derivados
    optimization/             # banco revisado e instâncias do problema 44
  notebooks/
    eda.ipynb
  src/
    supervised/
      data.py
      preprocess.py
      train_models.py
      evaluate.py
    optimization/
      problem.py
      repair.py
      genetic.py
      swarm.py
      immune.py
      experiment.py
  tests/
  results/
    runs/                     # registros brutos das execuções
    tables/
    figures/
  reports/
    relatorio.pdf
```

Os comandos já testados para a preparação dos dados estão no [guia de Rice](data/README.md). O README final reunirá os comandos das duas partes e a reprodução das saídas após os experimentos. A publicação de um repositório Git público e a tag `v1.0-submissao` pertencem à etapa de entrega.

## Histórico das decisões

| Data | Decisão |
| --- | --- |
| 11/11/2026 | Repositório iniciado e planejamento das três partes registrado; Rice recomendada entre as alternativas |
| 12/11/2026 | Elcio confirmou que a dupla escolheu Rice; planejamento da Parte 1 consolidado para essa base |
