# ETAI 2026/27 — Previsão de compras

Projeto de grupo da NOVA IMS para responder a duas perguntas sobre uma compra:

1. O cliente volta a comprar nos próximos 90 dias?
2. Quanto gastará nas compras seguintes durante esses 90 dias?

Esta é a base inicial do projeto. Já permite carregar e verificar os dados e começar a exploração. A limpeza, os modelos e a interface serão desenvolvidos pelo grupo.

## Por onde começar

1. Preparar o ambiente seguindo os passos abaixo.
2. Executar a verificação dos dados.
3. Abrir `notebooks/01_exploracao_inicial.ipynb`.
4. Combinar a divisão de tarefas em [PLANO.md](PLANO.md).

O Kaggle fica para a fase em que já tivermos um classificador e uma forma de avaliar os resultados. Confirmar entretanto a data de fecho da competição; a submissão é necessária para a respetiva componente da nota.

## Estrutura

```text
projecto/
├── Project_data/                 # CSV originais, mantidos localmente
├── notebooks/
│   └── 01_exploracao_inicial.ipynb
├── src/
│   ├── data.py                   # Leitura da configuração e dos CSV
│   └── check_data.py             # Verificação inicial por terminal
├── models/                       # Modelos guardados, numa fase posterior
├── results/                      # Resultados e previsões gerados
├── docs/
│   └── GITHUB.md                 # Publicação e colaboração
├── config.yaml                   # Caminhos, nomes dos alvos e seed
├── requirements.txt             # Bibliotecas necessárias
├── PLANO.md                      # Tarefas do grupo
└── README.md
```

Os PDFs do enunciado podem continuar na raiz da pasta. Os CSV, PDFs locais, modelos e resultados gerados estão excluídos do Git. Quem clonar o repositório deve obter os quatro CSV da unidade curricular e colocá-los em `Project_data/`.

## Preparar o ambiente

É necessário ter Python instalado; recomendamos Python 3.12. Os comandos seguintes devem ser executados na pasta principal do projeto.

### Windows — PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.check_data
.\.venv\Scripts\python.exe -m jupyterlab
```

### Mac — Terminal

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m src.check_data
./.venv/bin/python -m jupyterlab
```

Se o comando de criação do ambiente não existir, instalar Python 3.12 a partir de [python.org](https://www.python.org/downloads/). Não é necessário ativar o ambiente: os comandos usam diretamente o Python da pasta `.venv`.

Depois de abrir o JupyterLab, escolher o notebook de exploração. Se for usado VS Code, selecionar também o interpretador de `.venv` para o notebook.

## O que a verificação faz

O comando `python -m src.check_data`, executado com o Python do ambiente, confirma a presença dos quatro CSV, mostra as suas dimensões, verifica identificadores e a correspondência da submissão com o teste. Também assinala linhas sem atributos e alvos de regressão ausentes em compras com retorno.

O comando lê os dados sem os modificar. Não treina modelos nem gera uma submissão Kaggle.

## Regras simples para o grupo

- Manter os CSV originais intactos. As decisões de limpeza devem ficar em código.
- Usar caminhos relativos a partir da configuração; evitar caminhos pessoais como `C:\Users\...`.
- Combinar quem altera cada notebook para evitar conflitos.
- Guardar código reutilizável em `src/` e exploração em `notebooks/`.
- Antes de partilhar um notebook, reiniciar o kernel e executar todas as células por ordem; limpar os outputs guardados para reduzir conflitos e não publicar dados.
- Explicar as decisões tomadas, sobretudo exclusões de dados e escolha dos modelos.

## O que faremos depois

A sequência está em [PLANO.md](PLANO.md): limpeza e validação temporal, classificação, regressão, explicabilidade e interface. No fim, as duas tarefas terão comandos próprios de treino e previsão.

Repositório do grupo: [ampmsg6/etai-2627-projeto](https://github.com/ampmsg6/etai-2627-projeto). Para obter uma cópia e trabalhar em conjunto, seguir [docs/GITHUB.md](docs/GITHUB.md).
