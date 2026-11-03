# Trabalhar em grupo no GitHub

Repositório: [ampmsg6/etai-2627-projeto](https://github.com/ampmsg6/etai-2627-projeto).

O repositório é privado. O proprietário deve convidar os restantes membros nas definições do repositório; cada pessoa precisa de aceitar o convite antes de conseguir obter uma cópia.

Para usar os comandos abaixo é necessário ter Git instalado. Também se pode usar o GitHub Desktop para clonar, criar ramos, guardar alterações e publicar.

## Primeira utilização — restantes membros

```bash
git clone https://github.com/ampmsg6/etai-2627-projeto.git
cd etai-2627-projeto
```

Depois, colocar os quatro CSV em `Project_data/` e seguir a instalação no README principal. Os CSV e PDFs locais não são partilhados através do Git.

## Para cada tarefa

Começar com a versão atual e criar um ramo próprio. Exemplo para exploração:

```bash
git switch main
git pull --ff-only
git switch -c trabalho/exploracao
```

Depois de fazer e verificar as alterações:

```bash
git add .
git status
git commit -m "Explorar ausencias nos dados"
git push -u origin trabalho/exploracao
```

Antes do commit, verificar em `git status` quais os ficheiros que serão partilhados. Abrir um Pull Request no GitHub para outra pessoa do grupo ler antes de juntar à `main`. Cada tarefa deve ter um nome de ramo diferente. Evitar que duas pessoas alterem o mesmo notebook ao mesmo tempo.

Referência: [guia oficial do GitHub para publicar código local](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github).
