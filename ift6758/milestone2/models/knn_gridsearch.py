# Code for the task 6

import wandb
import joblib
import pandas as pd
import time

from ift6758.milestone2.models.data import load_features, split_data_train, REPO_ROOT, TRAIN_SEASONS
from ift6758.milestone2.models.plot import all_plot
from ift6758.milestone2.models.train_baselines import FIGURE_DIR, MODEL_DIR, WANDB_ENTITY, WANDB_PROJECT
from ift6758.milestone2.src.data_wandb import evaluate, data_config
from ift6758.milestone2.models.train_decision_tree import FEATURES, SEED, VALIDATION_SIZE, NUMERIC_FEATURES, CATEGORICAL_FEATURES

import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.neighbors import KNeighborsClassifier
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectPercentile, chi2
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import make_column_selector as selector
from sklearn.model_selection import GridSearchCV, StratifiedKFold

# GridSearch values
PARAM_GRID = {
    "classifier__n_neighbors": [25, 50, 100, 200, 400],
    "classifier__weights": ["uniform", "distance"],
    "classifier__p": [1, 2],
}

# Wandb
WANDB_GROUP = "knn"
FINAL_MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "final_model"
REGISTERY_PATH = "wandb-registry-model/xG-models"


# ici **knn_params permet de passer tous les hyperparamètres de l'arbre
def build_knn_pipeline(numeric_features=NUMERIC_FEATURES, categrical_features = CATEGORICAL_FEATURES, **knn_params) -> Pipeline:
    """
    One-hot encode the categorical features, standardise numerical one.
    param:
        **knn_params : Hyperparameters of KNNClassifier (ex: max_depth=6)
        features : Liste de features pour l'entrainement

    return:
        knn pipeline

    """
    # code modified from sklearn documentation example
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            # ("selector", SelectPercentile(chi2, percentile=50)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categrical_features),
        ]
    )
    clf = Pipeline(
        steps=[("preprocessor", preprocessor), ("classifier", KNeighborsClassifier(**knn_params))]
    )

    return clf


def train_knn(name, model, X_train, y_train, X_val, y_val, tags, register=False):

    # On renomme chaque paramètre avec le préfix "knn_" e.g.(knn_n_neighbors,knn_weights) for clarity
    knn_params = {f"knn_{key}": value for key, value in model.named_steps["classifier"].get_params().items()}  # KNN: étape "classifier"
    # Information on model configuration
    config = {
        "model": "KNeighborsClassifier",  # KNN
        **knn_params,
        **data_config(
                seasons=TRAIN_SEASONS,
                game_type="02",
                seed=SEED,
                val_ratio=VALIDATION_SIZE,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
            )
    }
    run = wandb.init(
        entity=WANDB_ENTITY,
        project=WANDB_PROJECT,
        name=name,
        group=WANDB_GROUP,
        job_type="train",
        tags=tags,
        config=config,
    )
    # Start of training
    start = time.time()
    model.fit(X_train, y_train)
    fit_seconds = time.time() - start

    # visualisation
    # We make sure to identifiy the right column. We want to see goal, as that is what we are looking for.
    goal_column = list(model.classes_).index(1)
    # timstamp
    start = time.time()
    proba = model.predict_proba(X_val)[:, goal_column]
    predict_seconds = time.time() - start

    # Evaluation
    metrics = {
        **evaluate(model, X_val, y_val, prefix="val"),
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
    }
    # Make sure we can use the name as prefix for file name.
    new_name = name.replace(" ", "_").replace("=", "")
    # Call our previously made all_plot
    figures = all_plot(y_val, {name: proba}, out_dir=FIGURE_DIR, prefix=new_name)
    # Send everything to wandb
    run.log(
        {
            **metrics,
            **{
                f"fig_{fig_name}": wandb.Image(fig)
                for fig_name, fig in figures.items()
            },
        }
    )
    plt.close("all")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    pred_path = MODEL_DIR / f"{new_name}_val_predictions.csv"
    pd.DataFrame({"is_goal": y_val, "proba": proba}, index=X_val.index).to_csv(
        pred_path
    )
    run.log_artifact(pred_path, name=f"{new_name}_val_predictions", type="predictions")

    model_path = MODEL_DIR / f"{new_name}.joblib"
    joblib.dump(model, model_path)
    artifact = run.log_artifact(model_path, name=new_name, type="model", tags=tags)
    # On enregistre le fichier final pour la section 7. Need register to be true
    if register:
        run.link_artifact(artifact, target_path=REGISTERY_PATH)

    run.finish()
    return proba, metrics

# GridSearchcv
def tune_knn(X_train, y_train, param_grid=PARAM_GRID, n_splits=10) -> GridSearchCV:
    """
    Search the best knn hyperparameters with stratified k-fold cross-validation on the training set.

    param:
        X_train (pd.DataFrame) : Training features
        y_train (pd.Series) : Training target (is_goal)
        param_grid (dict) : Grid of hyperparameters
        n_splits (int) : Number of folds

    return:
        GridSearchCV : Fitted search
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    search = GridSearchCV(
        build_knn_pipeline(),
        param_grid=param_grid,
        scoring="neg_log_loss",
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=False,
        verbose=1,
    )
    search.fit(X_train, y_train)
    return search

def grid_search_log(search: GridSearchCV,seasons,gametype,seed,val_ratio,X_train,y_train,X_val,y_val) -> None:
    """
    Logs combination tested by the GridSearch as a wandb table. We also could have used
    wandb sweep.

    :param search:
    :param seasons:
    :param gametype:
    :param seed:
    :param val_ratio:
    :param X_train:
    :param y_train:
    :param X_val:
    :param y_val:
    :return:
    """
    # remove columns with dictionnary
    results = pd.DataFrame(search.cv_results_).drop(columns="params")
    # Construct a list of pd.Series with columns containing parameters
    param_columns = [c for c in results.columns if c.startswith("param_")]
    # make sure evry parameters is a str, mainly for None parameters
    results = results.astype({c: str for c in param_columns})

    run = wandb.init(
        entity=WANDB_ENTITY,
        project=WANDB_PROJECT,
        name="KNN gridsearch",
        group=WANDB_GROUP,
        job_type="tuning",
        tags=["Question6", "KNN", "gridsearch"],
        config={
            "param_grid": PARAM_GRID,
            "cv_folds": search.cv.get_n_splits(),
            "scoring": "neg_log_loss",
            **data_config(
                seasons=seasons,
                game_type=gametype,
                seed=seed,
                val_ratio=val_ratio,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
            ),
        },
    )
    run.log({"cv_results": wandb.Table(dataframe=results)})
    run.summary["best_params"] = search.best_params_
    run.summary["best_cv_log_loss"] = -search.best_score_
    run.finish()



if __name__ == "__main__":
    df = load_features()
    X_train, X_val, y_train, y_val = split_data_train(
        df, features=FEATURES, seed=SEED, validation_size=VALIDATION_SIZE
    )
    tags = ["Question6", "KNN"]
    probas = {}

    # First run of base knn
    probas["Base KNN"], _ = train_knn(
        "Base KNN",
        build_knn_pipeline(),
        X_train,
        y_train,
        X_val,
        y_val,
        tags + ["no_tuning"],
    )

    # Grid search on a sample of the training set
    search = tune_knn(X_train, y_train, n_splits=10)
    grid_search_log(search, seasons=TRAIN_SEASONS, gametype="02", seed=SEED, val_ratio=VALIDATION_SIZE,
                    X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val)
    best = {
        key.removeprefix("classifier__"): value for key, value in search.best_params_.items()
    }

    # Best hyperparameters trained again on the full training set
    probas["KNN after GridSearch"], _ = train_knn(
        "KNN after GridSearch",
        build_knn_pipeline(**best),
        X_train,
        y_train,
        X_val,
        y_val,
        tags + ["tuned"],
    )

    # Blog figures
    all_plot(y_val, probas, out_dir=FIGURE_DIR, prefix="Q6_knn")