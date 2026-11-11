# Trabalho 2 - Inteligência Artificial

Planejamento de desenvolvimento em Python para Elcio e Kauã, referente à disciplina G05IART0.02, CEFET-MG, 2026/2.

**Entrega prevista no enunciado: 03/12/2026.** O trabalho vale 20 pontos: Parte 1, 8 pontos; Parte 2, 8 pontos; comparação, documentação e entrega, 4 pontos.

## Situação em 11/11/2026

O repositório Git local foi criado em uma pasta nova chamada `trabalho2-ia`. Esta versão contém somente planejamento. Não há algoritmos, experimentos, resultados, instalação executável ou repositório remoto publicados.

Decisões da dupla:

- Linguagem: Python.
- Desenvolvimento cooperativo e equilibrado, com revisão cruzada e compreensão das duas partes por ambos.
- Problema da Parte 2: **44. Montagem de prova a partir de banco de questões equilibrando dificuldade e tópicos.**
- Entradas pedagógicas: número de questões, dificuldade geral desejada, tempo máximo e extensão do conteúdo.
- Relação desejada: conteúdo mais extenso leva a uma prova mais tranquila; conteúdo curto permite uma prova mais difícil.
- AG, PSO binário e CLONALG serão implementados pela dupla, usando um avaliador comum.

**Base recomendada, ainda não escolhida pela dupla:** Rice (Cammeo and Osmancik), UCI, classificação de variedades de arroz por medidas dos grãos. O planejamento da Parte 1 usa essa hipótese para já ser executável como roteiro. A escolha precisa ser apresentada ao professor antes dos experimentos definitivos.

## Proposta técnica resumida da Parte 2

**Problema oficial:** 44. Montagem de prova a partir de banco de questões equilibrando dificuldade e tópicos. O objetivo oficial é minimizar desvio de dificuldade/tópicos.

**Instâncias propostas:** um banco didático revisado de aproximadamente 80 questões de fundamentos de programação, quatro tópicos e três cenários fixos: 10, 15 e 20 questões, com limites de tempo e extensão de conteúdo previamente definidos. Um caso separado de oito questões permitirá conferir o avaliador por enumeração. Os números são propostas, ainda sem dados ou resultados.

**Variáveis e representação:** máscara binária de inclusão de questões e uma ordem de apresentação. A máscara identifica o subconjunto; a aleatoriedade vem da amostragem e dos operadores. A ordem será uma permutação reproduzível das questões selecionadas e não alterará o custo na simplificação proposta.

**Função objetivo proposta:** minimizar uma soma normalizada do desvio entre a dificuldade média e o alvo fixo e do desvio da distribuição de tópicos. Penalidades por violações ficam separadas do objetivo original. Quantidade exata, cobertura mínima dos tópicos e tempo máximo definem viabilidade.

**Operadores preliminares:** AG com torneio, cruzamento uniforme, mutação por troca e reparo; PSO binário com velocidade, sigmoide, amostragem e reparo de quantidade/cobertura; CLONALG com afinidade derivada do mesmo custo, clonagem por qualidade e hipermutação por substituição de questões. Nenhum método modifica a dificuldade cadastrada das questões nem o alvo da instância.

**Comparação:** três métodos, três cenários, dez sementes por combinação, orçamento inicial proposto de 5.000 avaliações por execução. Uma referência aleatória será medida separadamente. Pesos, orçamento, cenários e parâmetros serão congelados antes da comparação final.

Esta seção é a proposta a apresentar no acompanhamento com o professor; não registra aprovação já obtida.

## Próximas decisões

1. Elcio e Kauã escolherem a base da Parte 1; Rice é a recomendação.
2. Apresentarem a escolha da base e a proposta do problema 44 ao professor.
3. Confirmarem a interpretação de máscara/ordem e da observação sobre o CLONALG.
4. Confirmarem quais limites devem receber penalização. Elcio informou que não recorda o sentido exato da anotação feita em aula.
5. Ajustarem o esforço estimado à disponibilidade real da dupla.

O código futuro deverá ser simples, consistente, explicado por comentários técnicos úteis e compreendido pelos dois integrantes. Referências, dados e contribuições devem ser registrados com precisão. O plano não prevê textos de conversa no código, dependências sem função, resultados inventados ou afirmações de autoria sem fundamento.

## Estrutura futura

As pastas abaixo descrevem a arquitetura planejada; não indicam arquivos já implementados.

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

Na implementação, os comandos de instalação e execução serão acrescentados depois de testados. Todo caminho usado pelo programa será relativo ao projeto ou recebido por argumento. A publicação de um repositório Git público e a tag `v1.0-submissao` pertencem à etapa de entrega.
