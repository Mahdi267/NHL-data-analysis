# La métodologie du Gridsearch, du Pipeline et du Fientuning est fortwmwnt inspiré de l'entrainement des modèles du projet NHL_Game_Prediction
# Source 1: NHL_Game_Prediction/Modeling Final.ipynb de gschwaeb lien Github: https://github.com/gschwaeb/NHL_Game_Prediction/blob/master/Modeling%20Final.ipynb

import time

import joblib
import numpy as np
import pandas as pd
import wandb
from bs4.builder import FAST
from sklearn.compose import ColumnTransformer
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from sklearn.model_selection import ParameterGrid, StratifiedKFold, cross_validate

from ift6758.milestone2.models.data import load_features, split_data_train, TRAIN_SEASONS
from ift6758.milestone2.models.train_baselines import (
    SEED, VALIDATION_SIZE, WANDB_ENTITY, WANDB_PROJECT, MODEL_DIR, FIGURE_DIR,
)
from ift6758.milestone2.models.plot import all_plot
from ift6758.milestone2.src.data_wandb import evaluate, data_config

# CONSTANTES
NUMERIC_FEATURES = [
    "game_seconds", "period", "x_coord", "y_coord", "distance", "angle",
    "last_x_coord", "last_y_coord", "time_from_last", "distance_from_last",
    "rebound", "change_angle", "speed", "empty_net",
]
# GridSearch values
PARAM_GRID = {
    "tree__max_depth": [9,10,11,12],
    "tree__min_samples_leaf": [400,500,600],
    "tree__criterion": ["gini","entropy","log_loss"],
}
# For comparison with Xgboost
PART4_NUMERIC = [f for f in NUMERIC_FEATURES if f != "empty_net"]

CATEGORICAL_FEATURES = ["shot_type", "last_event_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
PART4_FEATURES = PART4_NUMERIC + CATEGORICAL_FEATURES

# Wandb
WANDB_GROUP = "decision_tree"
FINAL_MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "final_model"
REGISTERY_PATH = "wandb-registry-model/xG-models"

def load_data(features=FEATURES):
    df = load_features()
    return split_data_train(df, features, seed=SEED, validation_size=VALIDATION_SIZE)

# ici **tree_params permet de passer tous les hyperparamètres de l'arbre
def build_pipeline(numeric_features=NUMERIC_FEATURES, **tree_params) -> Pipeline:
    """
    One-hot encode the categorical features, keep the numeric ones as they are.
    When done, fits a decision tree.
    param:
        **tree_params : Hyperparameters of DecisionTreeClassifier (ex: max_depth=6)
        features : Liste de features pour l'entrainement

    return:
        Decision tree pipeline

    """
    # Traitement des données différent selon les colonnes et préalables à l'entrainement (inspirée par Source 1)
    preprocess = ColumnTransformer(
        transformers=[
            # Transforme données catétorique sans importance d'ordre en one-hot (shot_type,last_event_type)
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore" # Ignore pour les catégories pas vu https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html
                ),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", "passthrough", numeric_features),
        ],
        verbose_feature_names_out=False,
    )
    # Arbre
    tree = DecisionTreeClassifier(random_state=SEED, **tree_params)

    return Pipeline([("preprocess", preprocess), ("tree", tree)])

# GridSearchcv
def tune_tree(X_train, y_train, param_grid=PARAM_GRID, n_splits=10) -> GridSearchCV:
    """
    Search the best tree hyperparameters with stratified k-fold cross-validation on the training set.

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
        build_pipeline(),
        param_grid=param_grid,
        scoring="neg_log_loss",
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=True,
        verbose=1,
    )
    search.fit(X_train, y_train)
    return search

def tree_observation(model: Pipeline, max_depth: int = 3):
    """
    Show the first levels of the fitted tree as text and as a figure.

    param: 
        model (Pipeline) : Fitted pipeline
        max_depth (int) : Number of levels to display
        
    return: 
        tuple[str, plt.Figure] : Text of the yes/no questions, figure of the tree
    """
    tree = model.named_steps["tree"]
    names = model.named_steps["preprocess"].get_feature_names_out()

    # Afficher question oui/non de l'arbre en texte
    text = export_text(tree, feature_names=list(names), max_depth=max_depth, show_weights=True, decimals=2)

    # Afficher question oui/non de l'arbre en graphique
    fig, ax = plt.subplots(figsize=(20, 8))
    plot_tree(
        tree,
        max_depth=max_depth,
        feature_names=names,
        class_names=["no goal", "goal"],
        filled=True,
        proportion=True,
        fontsize=8,
        ax=ax,
    )
    return text, fig

def grid_search_log(search: GridSearchCV,seasons,gametype,seed,val_ratio,X_train,y_train,X_val,y_val) -> None:
    """Logs combination tested by the GridSearch as a wandb table. We also could have used
    wandb sweep.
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
        name="DT gridsearch",
        group=WANDB_GROUP,
        job_type="tuning",
        tags=["Question6", "DecisionTree", "gridsearch"],
        config={
            "param_grid": PARAM_GRID,
            "cv_folds": 5,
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

def train_tree(name,model,X_train, y_train,X_val,y_val,tags,register=False):

    # On renomme chaque paramètre avec le préfix "tree_" e.g.(tree_max_depth,tree_criterion) for clarity
    tree_params = {f"tree_{key}": value for key, value in model.named_steps["tree"].get_params().items()}
    # Information on model configuration
    config = {
        "model": "DecisionTreeClassifier",
        **tree_params,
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
    # Evaluation
    tree = model.named_steps["tree"]
    metrics = {
        **evaluate(model,X_train,y_train,prefix="train"), # ** pour accomoder d'autre métrique au besoin
        **evaluate(model, X_val, y_val, prefix="val"),
        "depth": tree.get_depth(),
        "n_leaves": tree.get_n_leaves(),
        "fit_seconds": fit_seconds,
    }
    # visualisation
    # We make sure to identifiy the right column. We want to see goal, as that is what we are looking for.
    goal_column = list(model.classes_).index(1)
    proba = model.predict_proba(X_val)[:, goal_column]
    # Make sure we can use the name as prefix for file name.
    new_name = name.replace(" ", "_").replace("=", "")
    # Call our previously made tree_observation and all_plot
    figures = all_plot(y_val, {name: proba}, out_dir=FIGURE_DIR, prefix=new_name)
    _, tree_fig = tree_observation(model, max_depth=3)
    # Send everything to wandb
    run.log(
        {
            **metrics,
            **{
                f"fig_{fig_name}": wandb.Image(fig)
                for fig_name, fig in figures.items()
            },
            "fig_tree_top": wandb.Image(tree_fig),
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

if __name__ == "__main__":
    X_train, X_val, y_train, y_val = load_data()
    tags = ["Question6", "DecisionTree"]
    probas = {}
    # First run of base decision tree.
    probas["Base DT"], _ = train_tree(
        "Base DT",
        build_pipeline(),
        X_train,
        y_train,
        X_val,
        y_val,
        tags + ["no_tuning"],
    )
    # Grid search to select best params
    search = tune_tree(X_train, y_train)
    grid_search_log(search,seasons=TRAIN_SEASONS,gametype="02",seed=SEED,val_ratio=VALIDATION_SIZE,X_train=X_train,y_train=y_train,X_val=X_val,y_val=y_val)
    best = {
        key.removeprefix("tree__"): value for key, value in search.best_params_.items()
    }

    probas["DT after GridSearch"], _ = train_tree(
        "DT after GridSearch",
        build_pipeline(**best),
        X_train,
        y_train,
        X_val,
        y_val,
        tags + ["tuned", "final"],
        register=False,
    )

    X_train4, X_val4, y_train4, y_val4 = load_data(PART4_FEATURES)

    probas["DT tuned no empty_net"], _ = train_tree(
        "DT tuned no empty_net",
        build_pipeline(numeric_features=PART4_NUMERIC, **best),
        X_train4,
        y_train4,
        X_val4,
        y_val4,
        tags + ["tuned", "no_empty_net"],
    )

    # Blog figures: all decision trees on the same 4 figures
    all_plot(y_val, probas, out_dir=FIGURE_DIR, prefix="Q6_decision_tree")
    text, fig = tree_observation(model=search.best_estimator_, max_depth=3)
    #print(text)
    fig.savefig(FIGURE_DIR / "Q6_DT_tree_tuned_top.png", dpi=150, bbox_inches="tight")
    
    

    # X_train, X_val, y_train, y_val = load_data()
    #
    ##No tuning, base decisiontree model
    # default = build_pipeline().fit(X_train, y_train)
    # print("No tuning     ", evaluate(default, X_val, y_val))
    #
    ##Hand-picked depth
    # depth6 = build_pipeline(max_depth=6).fit(X_train, y_train)
    # print("max_depth=6   ", evaluate(depth6, X_val, y_val))
    #
    ##GridSearch
    # search = tune_tree(X_train, y_train)
    # print("Best params   ", search.best_params_, "| CV log loss", -search.best_score_)
    # tuned = search.best_estimator_
    # print("GridSearch    ", evaluate(tuned, X_val, y_val))
    # grid_search_log(search,seasons=TRAIN_SEASONS,gametype="02",seed=SEED,val_ratio=VALIDATION_SIZE,X_train=X_train,y_train=y_train,X_val=X_val,y_val=y_val)
    # model = search.best_estimator_
    ##Printout results in graphics
    # text, fig = tree_observation(model=model, max_depth=4)
    ##print(text)
    # fig.savefig(FIGURE_DIR / "DT_tree_top.png", dpi=150, bbox_inches="tight")