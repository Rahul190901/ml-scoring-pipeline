# ML Training & Scoring Pipeline

An end-to-end tabular classification pipeline: trains and compares several models,
tracks every experiment in **MLflow**, promotes the winner to the **model registry**,
and serves it through a **FastAPI** scoring API.

Built around a question that matters more than model choice: *on imbalanced data, how
do you avoid fooling yourself?* Most of the design decisions below exist to answer that.

```
CSV / dataset
   │
   ├─► validate ─► split (stratified) ─► preprocessing inside the Pipeline
   │                                        │
   │                  ┌─────────────────────┼─────────────────────┐
   │            logistic reg.          random forest        gradient boosting
   │                  └────────── cross-validated (PR-AUC) ───────┘
   │                                        │
   │                            select best on CV score
   │                                        │
   └──────► MLflow: params, metrics, plots, model ─► registry ─► FastAPI /predict
```

---

## Design decisions worth defending

**PR-AUC, not accuracy, as the selection metric.** On an imbalanced target a model
that always predicts the majority class can look excellent by accuracy while being
useless. Average precision (PR-AUC) focuses on performance for the positive class.
Accuracy is still logged — just never used to choose.

**Preprocessing lives inside the sklearn `Pipeline`.** Imputation and scaling are fit
on the training fold only. Doing it to the whole dataframe up front leaks validation
information into training and produces cross-validation scores that quietly overstate
real performance.

**Model selection uses the cross-validated score, not the test score.** Choosing by
test performance turns the test set into a training signal, and the reported number
stops being an honest estimate.

**The decision threshold is tuned, not assumed.** The default 0.5 cutoff is arbitrary
when classes are imbalanced. The threshold that maximises F1 is selected on held-out
data, logged with the run, and used by the scoring service — so the API scores exactly
the way the model was evaluated.

**Calibration is measured separately.** A model can rank cases perfectly while its
probabilities are badly calibrated. If those scores drive decisions or thresholds, that
matters, so Brier score is tracked alongside the ranking metrics.

**Class imbalance handled via `class_weight="balanced"`** rather than resampling: no
synthetic rows, no extra dependency, and it applies correctly inside cross-validation.

---

## Results (demo dataset)

Breast Cancer Wisconsin, 569 rows × 30 features, 37% positive class. Reproduce with
`make train`.

| Metric | Selected model (logistic regression) |
|---|---|
| PR-AUC | 0.993 |
| ROC-AUC | 0.995 |
| F1 | 0.964 |
| Precision | 0.976 |
| Recall | 0.952 |
| Accuracy | 0.974 |
| Brier | 0.022 |
| Tuned threshold | 0.563 |

Cross-validated PR-AUC on the training split: **0.994**.

Worth being blunt: this dataset is clean, small and separable, so these numbers are
high and *not* evidence that the modelling is clever. The point of the project is the
pipeline and evaluation discipline, which is what transfers to messier data.

---

## Running it

```bash
pip install -r requirements.txt

make train      # trains, logs to MLflow, registers the best model
make ui         # MLflow UI at http://localhost:5000
make serve      # scoring API at http://localhost:8000/docs
make test       # 19 tests
```

Train on your own data instead:

```bash
PYTHONPATH=. python -m scripts.train --csv data/your_data.csv
```

(set `target_column` in `config.yaml` to match your file)

### Scoring

```bash
curl -X POST localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"records": [{"mean radius": 17.99, "mean texture": 10.38, "...": 0}]}'
```

```json
{
  "predictions": [{"probability": 0.9998, "prediction": 1}],
  "threshold_used": 0.5633,
  "model_source": "models:/risk-classifier/latest"
}
```

Batch scoring:

```bash
PYTHONPATH=. python -m scripts.score_batch --input data/sample_input.csv --output scored.csv
```

---

## API

| Method | Endpoint   | Purpose                                        |
|--------|------------|------------------------------------------------|
| `GET`  | `/health`  | Liveness + whether a model is loaded           |
| `POST` | `/predict` | Score records; optional threshold override     |
| `POST` | `/reload`  | Hot-swap the model (e.g. to a new registry version) |

The model is loaded **once at startup**, not per request — loading dominates inference
cost. `/reload` exists so a new registry version can be rolled out without a restart.

---

## Configuration

Everything trainable lives in `config.yaml`, which is logged with each run so any
result can be traced back to the exact configuration that produced it.

```yaml
experiment_name: tabular-risk-classifier
target_column: target
split:      {test_size: 0.2, random_state: 42, stratify: true}
training:   {cv_folds: 5, scoring: average_precision, handle_imbalance: true}
models:     [logistic_regression, random_forest, gradient_boosting]
registry:   {model_name: risk-classifier, promote_if_better: true}
```

Environment variables: `MLFLOW_TRACKING_URI` (default `sqlite:///mlflow.db`),
`MODEL_URI`, `DECISION_THRESHOLD`.

MLflow uses a SQLite backend rather than the `./mlruns` file store: the file store is
in maintenance mode as of MLflow 3 and the model registry requires a database backend.

---

## What MLflow captures per run

- Parameters: model type, CV folds, scoring metric, imbalance handling, tuned threshold
- Metrics: CV mean/std, plus PR-AUC, ROC-AUC, F1, precision, recall, accuracy, Brier
- Artifacts: confusion matrix, precision-recall curve, `results.json` comparing candidates
- The fitted sklearn Pipeline (preprocessing + model together, so serving cannot drift
  from training)

Each candidate is a nested run under a `model-selection` parent, so the comparison is
visible in one view.

---

## Tests

```bash
make test      # 19 tests
```

Covering: dataset validation rejecting missing/NaN/single-class targets; preprocessing
imputing and surviving unseen categories at inference; metrics distinguishing ranking
from calibration; a full training run reaching a real signal (ROC-AUC > 0.9); and the
API contract, including that changing the threshold changes labels but never
probabilities.

---

## Project layout

```
ml/
  config.py     typed config loaded from YAML
  data.py       loading + validation that fails early
  features.py   leak-free preprocessing (ColumnTransformer)
  models.py     candidate models with consistent imbalance handling
  evaluate.py   metrics, threshold search, diagnostic plots
  train.py      orchestration + MLflow tracking and registry
service/main.py FastAPI scoring API
scripts/        train.py, score_batch.py
tests/          pytest suite
```

---

## Scope and limitations

- Binary classification on tabular data only. Multiclass and regression are not handled.
- No hyperparameter search — models use sensible fixed settings. Adding Optuna or
  `RandomizedSearchCV` inside the CV loop is the obvious next step.
- No drift monitoring or automated retraining. Production would need input-distribution
  monitoring and a scheduled retrain.
- SQLite tracking backend suits local/single-user work; a team would run a tracking
  server backed by Postgres with artifacts in S3.
- The demo dataset is small and clean, so the metrics are optimistic (see above).
