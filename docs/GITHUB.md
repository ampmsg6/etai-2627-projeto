# Working together on GitHub

Repository: [ampmsg6/etai-2627-projeto](https://github.com/ampmsg6/etai-2627-projeto).

The repository is private. The owner invites the other members in the repository settings, and each person accepts the invitation before cloning.

You need Git installed to use the commands below. GitHub Desktop can also clone, create branches, commit and publish.

## First time

```bash
git clone https://github.com/ampmsg6/etai-2627-projeto.git
cd etai-2627-projeto
```

Then follow the environment setup in the main README.

## Getting the latest version (pull)

Run it inside the project folder. The terminal path must end in `etai-2627-projeto`.

```bash
git status            # should say "nothing to commit"; commit your changes first otherwise
git switch main
git pull --ff-only    # only updates when there is no conflict
```

## For each task

Start from the latest version and create your own branch:

```bash
git switch main
git pull --ff-only
git switch -c work/eda
```

After making and checking your changes:

```bash
git add .
git status
git commit -m "Explore missing values"
git push -u origin work/eda
```

Before committing, check in `git status` which files will be shared. Open a Pull Request on GitHub so another group member reviews it before it is merged into `main`. Use a different branch name for each task, and avoid two people editing the same file at the same time.

Reference: [GitHub guide to adding local code](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github).
