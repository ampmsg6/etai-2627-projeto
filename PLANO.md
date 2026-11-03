# Plano do grupo

Preencher os responsáveis em conjunto. Cada pessoa pode liderar uma parte, mas todos devem compreender a solução para a defesa.

| Área | Responsável |
|---|---|
| Exploração e limpeza | A combinar |
| Classificação | A combinar |
| Regressão | A combinar |
| Integração, explicabilidade e interface | A combinar |

## Agora: conhecer os dados

- [ ] Todos conseguem preparar o ambiente e executar `src.check_data`.
- [ ] Explorar os quatro CSV no notebook inicial.
- [ ] Documentar as 65 linhas de treino sem atributos de compra.
- [ ] Distinguir ausências por falta de histórico de erros de registo.
- [ ] Investigar valores negativos e montantes anómalos nos históricos.
- [ ] Tratar os 229 positivos sem gasto futuro como alvo desconhecido, não como zero.
- [ ] Decidir se e como usar `clientes.csv`.

## A seguir: avaliação e primeiros modelos

- [ ] Definir validação temporal respeitando a janela de 90 dias dos alvos.
- [ ] Criar referências simples para classificação e regressão.
- [ ] Comparar pelo menos 5 algoritmos de classificação.
- [ ] Comparar pelo menos 4 algoritmos de regressão.
- [ ] Testar pré-processamento, criação/seleção de variáveis e hiperparâmetros.
- [ ] Registar resultados comparáveis e justificar as escolhas.

## Depois: juntar e entregar

- [ ] Guardar as duas pipelines e separar treino de previsão.
- [ ] Gerar e submeter previsões no Kaggle antes do fecho da competição.
- [ ] Explicar os dois modelos globalmente e em exemplos individuais.
- [ ] Criar uma interface simples para uma nova compra.
- [ ] Testar a execução seguindo o README num ambiente limpo.
- [ ] Preparar GitHub final, ZIP e defesa.

## Cuidados do enunciado

- Nunca usar `spend_next_90d` como variável da classificação.
- Não usar outras linhas de teste para prever uma linha de teste.
- Ajustar pré-processamento e seleção de variáveis apenas nos dados usados para treino em cada divisão.
- Não usar Lazy Predict ou ferramentas semelhantes de AutoML proibidas pelo enunciado.

O enunciado indica entrega a 22 de dezembro às 18h00, na edição 2026/27. Confirmar também a data e as regras específicas da competição Kaggle na plataforma da unidade curricular.
