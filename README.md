# UFC — Prediccion de peleas y analisis de valor de apuestas

Proyecto de ML que predice quien gana una pelea de UFC (`P(gana fighter_1)`) a partir de
estadisticas historicas de los peleadores, y despues evalua si esas probabilidades generan
oportunidades de apuesta explotables contra las cuotas de mercado.

## Estructura del proyecto

```
notebooks/     los 4 notebooks del proyecto (ver "Los notebooks" abajo)
src/           modulos fuente compartidos, importados por los notebooks
scraping/      pipeline de recoleccion de datos, se corre aparte, antes que todo lo demas
data/          datasets crudos y procesados (entrada/salida de scraping/ y de los notebooks)
photos/        headshots de peleadores, curados a mano, usados por auditoria_predicciones.ipynb
```

Mas lo que generan los notebooks al correr, en la raiz del proyecto:

```
final_artifact.pkl              modelo final + calibrador + features + oos predictions (Notebook 1)
{arquitectura}_artifact.pkl     idem, uno por arquitectura candidata (logistic/random_forest/xgboost),
                                 solo para comparar en plata en el Notebook 2
betting_results.pkl             resultados de la estrategia de apuestas elegida (Notebook 2)
```

`model_registry.csv`, `model_runs/` y `catboost_info/` son residuos de corridas viejas (un
experiment-tracker que se uso en su momento y un log de CatBoost); no los genera ni los lee
nada del pipeline actual.

### Los notebooks (`notebooks/`)

Tres corren en orden estricto y comparten estado solo a traves de los artefactos `.pkl` de
arriba (nunca se importan entre si). El cuarto es una herramienta aparte.

| # | Notebook | Que hace |
|---|----------|----------|
| 1 | `model_development.ipynb` | Todo el desarrollo del modelo: EDA, feature engineering, seleccion de modelo (logistic / random forest / xgboost / blend), calibracion, walk-forward de validacion. **Las cuotas de apuestas estan prohibidas aca** — el modelo predice sin verlas. Termina serializando `final_artifact.pkl`. |
| 2 | `betting_nb.ipynb` | Con el modelo **congelado** (solo lee `final_artifact.pkl`, nunca reentrena), busca y evalua una estrategia de apuestas: CLV, PnL, controles de placebo/slippage, comparacion contra el mercado. Termina serializando `betting_results.pkl`. |
| 3 | `final_model.ipynb` | La **unica** vez en todo el proyecto que se toca el bloque de test reservado. No reentrena nada: carga `final_artifact.pkl` y `betting_results.pkl` y presenta el veredicto final (predictivo + de apuestas). |
| — | `auditoria_predicciones.ipynb` | Herramienta standalone: reentrena dejando afuera las ultimas peleas, elige una muestra, predice, explica con SHAP y arma tarjetas visuales tipo "stand stats" por pelea. No es parte del pipeline 1→2→3. |

Cada notebook arranca agregando `src/` al `sys.path` (`sys.path.insert(0, "../src")`) antes de
importar los modulos propios, y todas sus rutas a `data/`/artefactos son relativas a la raiz del
proyecto (`../data/...`, `../final_artifact.pkl`, etc.) porque Jupyter usa la carpeta del propio
notebook como directorio de trabajo.

### Modulos fuente (`src/`)

| Archivo | Contenido |
|---|---|
| `feature_engineering.py` | Todo el feature engineering: record/historial, frame fisico, striking, grappling, ratings (Elo/Glicko/Glicko2), matchups, diffs, y la union de odds (`add_odds_features`, usada fuera del Notebook 1). |
| `utils.py` | Split temporal (`temporal_split`), aumentacion por intercambio de esquina (`balance_dataset`), comparacion/tuneo de modelos de boosting, folds de CV temporal. |
| `models.py` | Las clases de modelo del proyecto (`XGBoostModel`, `MajorityBaseline`, `BlendModel`), la factory de entrenamiento por arquitectura para el walk-forward (`make_train_predict_fn`), y el guardado/carga de artefactos (`save_artifact`/`load_artifact`). |
| `evaluation.py` | Metricas y diagnosticos de calidad predictiva (accuracy/AUC/calibracion), no de apuestas; y la mecanica generica de walk-forward (`walk_forward_predict`) que tambien usa `betting/`. |
| `betting/` | Paquete completo de analisis de valor de apuestas: seleccion de estrategia, bootstrap, CLV, comparacion contra el mercado, backtest walk-forward, controles de robustez (placebo/slippage/semillas) y graficos. |
| `analysis.py` | Helpers de EDA (overview, target, missing, variables fisicas, por categoria) usados en el Notebook 1. |
| `auditoria_utils.py` | Soporte exclusivo de `auditoria_predicciones.ipynb`: pipeline de reentreno/seleccion/SHAP y el render de las tarjetas visuales. |

### Scraping (`scraping/`)

Pipeline de recoleccion de datos, **independiente de los notebooks** — se corre una vez (o
cada tanto, para actualizar) desde la terminal, y su salida (`data/*.csv`) es lo que despues lee
el Notebook 1.

```
python scraping/builder.py            # corre todo el pipeline (fighters, events, fights, rounds, odds, dataset)
python scraping/builder.py --only fights --all-events
```

- `builder.py`: scrapea `ufcstats.com` (peleadores, eventos, peleas, rounds) y arma `data/dataset.csv`.
- `bfo_windows.py`: parche de Windows para el scraper de cuotas de BestFightOdds (usado internamente por `builder.py --odds`).

## Como correr el proyecto

1. `python scraping/builder.py` — genera `data/*.csv` (solo hace falta si no existen o se quieren actualizar).
2. `notebooks/model_development.ipynb` de punta a punta — genera `data/dataset_features.csv` y `final_artifact.pkl` (+ los `{arquitectura}_artifact.pkl` de comparacion).
3. `notebooks/betting_nb.ipynb` de punta a punta — genera `betting_results.pkl`.
4. `notebooks/final_model.ipynb` — presenta el resultado final. Solo se corre una vez en serio (abre el test reservado).
5. `notebooks/auditoria_predicciones.ipynb` — opcional, para predecir y armar tarjetas de una cartelera puntual.
