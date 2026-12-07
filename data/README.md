# Dados da Parte 1: Rice

## Escolha e origem

**Rice (Cammeo and Osmancik)** foi escolhida pela dupla em **12/11/2026** e apresentada ao professor, que autorizou seu uso na Parte 1. A tarefa é classificar a variedade do grão a partir das medidas tabulares disponibilizadas, sem processamento das imagens originais.

| Campo | Registro |
| --- | --- |
| Fonte | [UCI Machine Learning Repository, ID 545](https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik) |
| DOI do dataset | [10.24432/C5MW4Z](https://doi.org/10.24432/C5MW4Z) |
| Referência metodológica | Ilkay Cinar e Murat Koklu, 2019, conforme o registro do UCI |
| Licença informada na fonte | CC BY 4.0 |
| Arquivo | `Rice_Cammeo_Osmancik.arff` |
| Aquisição | 18/11/2026, pelo [ZIP oficial do UCI](https://archive.ics.uci.edu/static/public/545/rice%2Bcammeo%2Band%2Bosmancik.zip) |
| SHA-256 do ARFF | `1af97883100c89de2ea2972f7a28d428f4f1c14711a61defc0b0569e9eb65665` |
| Alvo | `Class`, com Cammeo e Osmancik |
| Dimensão conferida | 3.810 registros e sete atributos numéricos |
| Escolha pela dupla | 12/11/2026 |
| Apresentação ao professor | Base apresentada e autorizada para a Parte 1 |

Os sete atributos são `Area`, `Perimeter`, `Major_Axis_Length`, `Minor_Axis_Length`, `Eccentricity`, `Convex_Area` e `Extent`. A coluna `Class` é usada como alvo.

Referência do conjunto de dados: [Rice (Cammeo and Osmancik), UCI Machine Learning Repository (2019)](https://doi.org/10.24432/C5MW4Z).

## Obtenção e preparação

Na raiz do repositório, execute os comandos abaixo em PowerShell com Python 3.13:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.supervised.data
.\.venv\Scripts\python.exe -m src.supervised.prepare
```

O primeiro módulo confere o hash e preserva o ARFF e o aviso de citação em `data/raw/rice/`. O segundo gera `data/processed/split_manifest.json` com a auditoria, a semente e os IDs das partições. Ambos os diretórios são locais. Para usar um arquivo já obtido, passe seu caminho com `--entrada` ao módulo `prepare`.

## Auditoria e divisão

- 1.630 registros Cammeo e 2.180 Osmancik.
- A versão obtida tem zero valores ausentes ou infinitos, zero linhas repetidas e zero repetições no conjunto dos sete atributos.
- Divisão estratificada 80/20 com semente 2026, resultando em 3.048 registros de treino e 762 de teste. `row_id` é a posição da linha no ARFF, começando em zero.
- A validação interna usa cinco folds estratificados no treino e preserva grupos com medidas idênticas quando há duplicidades.

Para repetir a análise, abra o [notebook de Rice](../notebooks/eda.ipynb) com o kernel do ambiente virtual e execute todas as células após gerar o manifesto. As figuras são salvas em `results/figures/` com o prefixo `p1_eda_`.

## Dados da Parte 2

O banco de questões do problema 44 (`data/optimization/questions.csv`) é independente de Rice. Ele foi elaborado pela dupla para este trabalho e tem 80 questões de fundamentos de Python, com as colunas `id`, `topic`, `statement` (enunciado), `difficulty` (1 a 5), `estimated_minutes`, `source` e `concepts`. Dificuldade e tempo são estimativas didáticas.
