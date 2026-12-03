# This short file was made with the help of Claude to evaluate 
# 
from pathlib import Path

import joblib
import pandas as pd
import wandb
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

from ift6758.milestone2.models.data import (
    load_features, load_test, split_data_train, save_test_predictions_2_csv, PREDICTIONS_DIR,
)
from ift6758.milestone2.models.plot import all_plot
from ift6758.milestone2.models.train_baselines import (
    SEED, VALIDATION_SIZE, WANDB_ENTITY, WANDB_PROJECT, FIGURE_DIR,
)
from ift6758.milestone2.models.train_decision_tree import FEATURES as DT_FEATURES
from ift6758.milestone2.models.train_mlp import FEATURES as MLP_FEATURES
# Can't import from question 2
XGB_FEATURES = ['game_seconds', 'period', 'x_coord', 'y_coord', 'distance', 'angle',
                'shot_type', 'last_event_type', 'last_x_coord', 'last_y_coord',
                'time_from_last', 'distance_from_last', 'rebound', 'change_angle', 'speed']

# Based on Mahdi's fonction
def load_from_registry(run, collection, alias="latest"):
    """

    :param run:
    :param collection:
    :param alias:
    :return:
    """
    artifact = run.use_artifact(f"wandb-registry-model/{collection}:{alias}")
    model_dir = Path(artifact.download())
    model = joblib.load(next(model_dir.glob("*.joblib")))
    print(collection, "->", artifact.source_name)   # which version is evaluated
    return model

# XGboost needs its own category, else goal and cardle
def prepare_xgb(X_test):
    """

    :param X_test:
    :return:
    """
    # Get correct X_train from split_data_train of task 5
    X_train, _, _, _ = split_data_train(load_features(), XGB_FEATURES, seed=SEED, validation_size=VALIDATION_SIZE)
    X_test = X_test.copy()
    for col in ["shot_type", "last_event_type"]:
        X_test[col] = pd.Categorical(X_test[col], categories=X_train[col].astype("category").cat.categories)
    return X_test

# Needs prepare_xgb so not with import
MODELS = {
    "LR_distance":{"collection": "logreg-distance","features": ["distance"],"prepare": None},
    "LR_angle":{"collection": "logreg-angle","features": ["angle"],"prepare": None},
    "LR_distance_plus_angle": {"collection": "logreg-distance-angle",     "features": ["distance", "angle"], "prepare": None},
    "XGBoost":{"collection": "xgb_hyperparameter_tuning", "alias": "v0", "features": XGB_FEATURES,"prepare": prepare_xgb},
    "Decision_tree":{"collection": "DT_GridSarch","features": DT_FEATURES,"prepare": None},
    # pour le fun
    "MLP":{"collection": "mlp-best","features": MLP_FEATURES,"prepare": None},
}

# Task 8: TabFM predictions already computed on GPU (run 7er7h4ck)
TABFM_ARTIFACTS = {
    "02": "TabFM_task8_regular_predictions:v0",
    "03": "TabFM_task8_playoffs_predictions:v0",
}

def predict_test(run, name, spec, game_type):
    """

    :param run:
    :param name:
    :param spec:
    :param game_type:
    :return:
    """
    # Loads final from wnadb registry
    model = load_from_registry(run, spec["collection"], spec.get("alias", "latest"))
    # Get test data 2023/2024
    df_test = load_test(game_type)
    # solution de CLAUDE pour l'index de XGBoost après prepare
    X_test = df_test.dropna(subset=spec["features"])[spec["features"]]
    if spec["prepare"] is not None:
        X_test = spec["prepare"](X_test)
    # prediction
    proba = model.predict_proba(X_test)[:, 1]
    save_test_predictions_2_csv(df_test, X_test, proba, name, game_type)


def load_tabfm_predictions(run, game_type):
    """
    Get TabFM predictions from wandb and save them in the same format as the other models
    :param run: wandb run
    :param game_type: "02" for regular season, "03" for playoffs
    :return:
    """
    artifact = run.use_artifact(TABFM_ARTIFACTS[game_type])
    csv_path = next(Path(artifact.download()).glob("*.csv"))
    tabfm = pd.read_csv(csv_path)

    # TabFM csv only has a row index, so we take game_id and event_id from the test set in the same order
    df_test = load_test(game_type).reset_index(drop=True)
    assert len(tabfm) == len(df_test), "TabFM and test set don't have the same number of rows"
    assert (tabfm["is_goal"].values == df_test["is_goal"].values).all(), "TabFM rows are not in the test set order"

    out = df_test[["game_id", "event_id", "is_goal"]].copy()
    out["proba"] = tabfm["proba"].values
    out.to_csv(PREDICTIONS_DIR / f"TabFM_{game_type}.csv", index=False)

def metrics_table(merged, model_names):
    """

    :param merged:
    :param model_names:
    :return:
    """
    y = merged["is_goal"]
    rows = []
    for name in model_names:
        p = merged[name]
        rows.append({"model": name, "auc": roc_auc_score(y, p), "log_loss": log_loss(y, p),
                     "brier": brier_score_loss(y, p), "mean_proba": p.mean(), "goal_rate": y.mean()})
    return pd.DataFrame(rows)


def combine_predictions(game_type, model_names=MODELS):
    """

    :param game_type:
    :param model_names:
    :return:
    """
    merged = None
    for name in model_names:
        df = pd.read_csv(PREDICTIONS_DIR / f"{name}_{game_type}.csv")
        df = df.rename(columns={"proba": name})
        if merged is None:
            merged = df
        else:
            merged = merged.merge(df.drop(columns="is_goal"), on=["game_id", "event_id"], how="inner")

    return merged

if __name__ == "__main__":
    #run = wandb.init(entity=WANDB_ENTITY, project=WANDB_PROJECT, name="test Q7", job_type="test")
    #names = list(MODELS)
    #for game_type in ["02", "03"]:
    #    for name, spec in MODELS.items():
    #        predict_test(run,name, spec, game_type)
    #
    #    merged = combine_predictions(game_type, names)
    #    table = metrics_table(merged, names)
    #    print(game_type, len(merged), "\n", table)
    #    run.log({f"metrics_{game_type}": wandb.Table(dataframe=table)})
    #
    #    probas = {name: merged[name] for name in names}
    #    figs = all_plot(merged["is_goal"], probas, FIGURE_DIR, f"q7_test_{game_type}")
    #    run.log({f"{game_type}_{k}": wandb.Image(f) for k, f in figs.items()})
    #run.finish()
    run = wandb.init(
        entity=WANDB_ENTITY, project=WANDB_PROJECT, name="test Q8", job_type="test"
    )
    names = list(MODELS) + ["TabFM"]
    for game_type in ["02", "03"]:
        for name, spec in MODELS.items():
            predict_test(run, name, spec, game_type)
        load_tabfm_predictions(run, game_type)

        merged = combine_predictions(game_type, names)
        table = metrics_table(merged, names)
        print(game_type, len(merged), "\n", table)
        run.log({f"metrics_{game_type}": wandb.Table(dataframe=table)})

        probas = {name: merged[name] for name in names}
        figs = all_plot(
            merged["is_goal"], probas, FIGURE_DIR, f"q8_test_{game_type}"
        )
        run.log({f"{game_type}_{k}": wandb.Image(f) for k, f in figs.items()})
    run.finish()
