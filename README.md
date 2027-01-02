# UFC Predictive Boosting

**It picked Holloway over McGregor six days before the fight. 72%.**

A machine learning model that predicts who wins a UFC fight from the history of both fighters. It never sees the betting odds.

![Prediction card for Conor McGregor vs Max Holloway. The model picks Max Holloway with 72%](data/fight_cards/ufc329/00_conor_mcgregor_vs_max_holloway.png)

## UFC 329: 7 out of 10

The picks were [committed on July 5, 2026](https://github.com/agrosmanmoore/ufc-predictive-boosting/commit/471358a). The fights were on July 11.

![Scorecard of the ten UFC 329 predictions: seven hits and three misses](assets/ufc329_scorecard.svg)

Ten fights are a small sample. The full test is below. (Official results: [main card](https://www.ufc.com/news/ufc-329-mcgregor-vs-holloway-2-results), [prelims](https://www.ufc.com/news/ufc-329-mcgregor-vs-holloway-2-prelim-results).)

## 877 fights it did not train on

| | Accuracy | ROC AUC |
|---|---|---|
| Always picking the most common outcome | 56.4% | 0.500 |
| **This model, no odds** | **66.3%** | **0.699** |
| Same model, with the odds added | 70.2% | 0.757 |

The test set is the most recent 10% of the fights, split by date. Adding the odds improves the result, so the market has information that the statistics do not.

## Does it make money?

It was not proven. Over 745 simulated bets on those fights, the profit was not distinguishable from zero.

## How it works

- **Data:** fights, rounds and fighters scraped from ufcstats.com, from 1994 to June 2026.
- **Features:** 71 per fight, built only from what was known before it: striking, grappling, physique, inactivity and Elo and Glicko ratings.
- **Model:** a 50/50 blend of logistic regression and XGBoost, with calibrated probabilities.
- **Explanations:** SHAP chooses the six features drawn on each fight card.

## Run it

Run the notebooks in `notebooks/` in this order. The data is already in the repository, and `python scraping/builder.py` updates it.

| Notebook | What it does |
|---|---|
| `model_development.ipynb` | Explores the data, builds the features, and chooses and trains the model |
| `betting_nb.ipynb` | Tests betting strategies with the model frozen |
| `final_model.ipynb` | Scores the model on the 877 test fights |
| `auditoria_predicciones.ipynb` | Optional: predicts a new event and draws the fight cards |

The shared code is in `src/`. The notebooks are in Spanish.

Built with Tomás Vocos Conesa.
