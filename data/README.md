# Dados da Parte 1: Rice

## Escolha e origem

**Rice (Cammeo and Osmancik)** foi escolhida por Elcio e Kauã em **12/11/2026**. A tarefa será classificar a variedade do grão a partir das medidas tabulares já disponibilizadas, sem processamento das imagens originais.

| Campo | Registro de planejamento |
| --- | --- |
| Fonte | [UCI Machine Learning Repository, ID 545](https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik) |
| DOI do dataset | [10.24432/C5MW4Z](https://doi.org/10.24432/C5MW4Z) |
| Referência metodológica | Ilkay Cinar e Murat Koklu, 2019, conforme o registro do UCI |
| Licença informada na fonte | CC BY 4.0, consultada no planejamento de 11/11/2026 |
| Arquivo esperado | `Rice_Cammeo_Osmancik.arff` |
| Alvo | `Class`, com Cammeo e Osmancik |
| Dimensão publicada | 3.810 registros e sete atributos de entrada; conferir no arquivo obtido |
| Escolha pela dupla | Confirmada em 12/11/2026 |
| Apresentação ao professor | Ainda não informada |

Os sete atributos previstos são `Area`, `Perimeter`, `Major_Axis_Length`, `Minor_Axis_Length`, `Eccentricity`, `Convex_Area` e `Extent`. Na aquisição, conferir grafia, tipos e descrições no ARFF e no dicionário oficial. `Class` será usado somente como alvo.

Esta é a ficha inicial de planejamento. O arquivo ainda não foi baixado nem auditado nesta etapa. As dimensões e a licença acima são informações de origem já consultadas, não constatações de uma análise local.

## Procedimento de obtenção para a implementação

1. Abrir a página oficial do UCI indicada acima e obter o arquivo de download do dataset.
2. Preservar o material original em `data/raw/rice/`, extraindo o ARFF sem alterar seu conteúdo. Manter também os avisos e pedidos de citação que acompanharem os dados.
3. Registrar data de aquisição, endereço efetivamente usado, nome e hash SHA-256 do arquivo. Conferir a licença da versão obtida e copiar a citação recomendada pelo UCI para a documentação.
4. Ler o ARFF, conferir esquema e rótulos, converter bytes de rótulos para texto se necessário e auditar ausências, duplicidades e valores inválidos.
5. Registrar as contagens reais. Aplicar o protocolo de partições, preservando grupos quando necessário.

Não criar um hash, data de aquisição ou contagens de auditoria antes de obter os arquivos. Os caminhos são relativos à raiz do projeto. A pasta `data/raw/` está ignorada pelo Git; a entrega deve permitir obter novamente os mesmos dados por instruções ou pelo carregador que vier a ser implementado.

## Registro a completar na aquisição

- [ ] Data e endereço de obtenção registrados.
- [ ] Arquivo original e eventuais avisos preservados.
- [ ] Hash SHA-256 calculado e salvo no manifesto.
- [ ] Licença e citação da versão obtida conferidas.
- [ ] Contagens reais, tipos, rótulos, ausências e duplicidades registrados.
- [ ] IDs estáveis e regras de grupos definidos.
- [ ] Partições e folds persistidos sem usar o teste para decisões de modelagem.

**Responsável pela aquisição e auditoria:** Kauã. **Revisor:** Elcio. A interpretação da base e a EDA serão conduzidas por Elcio, com revisão de Kauã, conforme a divisão cooperativa.

## Dados da Parte 2

O banco de questões do problema 44 é independente de Rice e não usa o alvo do dataset de arroz para estimar a dificuldade das questões.
