import joblib
import wandb
import pandas as pd
from ift6758.milestone2.models.plot import all_plot
from ift6758.milestone2.models.data import load_features, split_data_train, TRAIN_SEASONS
from ift6758.milestone2.models.train_baselines import SEED, VALIDATION_SIZE, WANDB_ENTITY, WANDB_PROJECT, MODEL_DIR, FIGURE_DIR
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold, GroupShuffleSplit

NUMERIC_FEATURES = [
    "game_seconds", "period", "x_coord", "y_coord", "distance", "angle",
    "last_x_coord", "last_y_coord", "time_from_last", "distance_from_last",
    "rebound", "change_angle", "speed",
]
CATEGORICAL_FEATURES = ["shot_type", "last_event_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
PARAM_GRID = {
    "mlp__hidden_layer_sizes": [(32, 16), (64, 32), (64, 32, 16)],
    "mlp__alpha" : [0.0001, 0.001, 0.01],
}

def build_preprocess():
    # Transformer to rescale all numerical value to the 
    # same order of magnitude and encode categorical features
    # using one-hot encoding
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES)
        ]
    )

def build_model(**mlp_params):
    mlp = MLPClassifier(random_state=SEED, **mlp_params)
    return Pipeline([("preprocess", build_preprocess()), ("mlp", mlp)])

def train_and_log(name, mlp_params, X_train, X_val, y_train, y_val, tags, split="random"):
    config = {
        "model" : "MLPClassifier",
        "mlp_params" : mlp_params,
        "features" : FEATURES,
        "training_size" : len(X_train),
        "validation_ration" : VALIDATION_SIZE,
        "split" : split,
        "seasons" : TRAIN_SEASONS,
        "game_type" : "02",
        "seed" : SEED,
        "dataset" : "build_dataset_q4",
        "preprocessing" : "dropna, StandardScaler, OneHotEncoder",
    }

    run = wandb.init(entity=WANDB_ENTITY, project=WANDB_PROJECT, name=name, tags=tags, config=config)

    model = build_model(**mlp_params)
    model.fit(X_train, y_train)
    proba_val = model.predict_proba(X_val)[:, 1] # Only is_goal = 1 proba

    run.log({
        "val_auc" : roc_auc_score(y_val, proba_val),
        "val_log_loss" : log_loss(y_val, proba_val),
        "n_epochs" : model.named_steps["mlp"].n_iter_
    })

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / f"{name.replace(' ', '_')}.joblib"
    joblib.dump(model, model_path)
    run.log_artifact(model_path, name=model_path.stem, type="model")

    run.finish()

    return model, proba_val

def tune_mlp(X_train, y_train, param_grid=PARAM_GRID, n_splits=3):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    search = GridSearchCV(
        build_model(early_stopping=True),
        param_grid=param_grid,
        scoring="neg_log_loss",
        cv=cv,
        n_jobs=-1,
        refit=False,
        verbose=1,
    )

    search.fit(X_train, y_train)
    return search

def split_by_game(df, features, validation_size=VALIDATION_SIZE, seed=SEED):
    df = df.dropna(subset=features)
    gss = GroupShuffleSplit(n_splits=1, test_size=validation_size, random_state=seed)
    train_idx, val_idx = next(gss.split(df, df["is_goal"], groups=df["game_id"]))
    train = df.iloc[train_idx]
    val = df.iloc[val_idx]

    return train[features], val[features], train["is_goal"], val["is_goal"]

# Function made with claude to register the final model in Wandb
# If modified, also modify this function in train_baseline.py
def register_model(artifact_name, collection, aliases):
    run = wandb.init(entity=WANDB_ENTITY, project=WANDB_PROJECT, name=f"register {artifact_name}", job_type="register")
    artifact = run.use_artifact(f"{WANDB_ENTITY}/{WANDB_PROJECT}/{artifact_name}:latest")
    run.link_artifact(artifact, target_path=f"wandb-registry-model/{collection}", aliases=aliases)
    run.finish()

if __name__ == "__main__" :
    df = load_features()

    X_train, X_val, y_train, y_val = split_data_train(
        df, FEATURES, validation_size=VALIDATION_SIZE, seed=SEED
    )

    print(df.shape)
    # En retirant les NaN, on est passé de 520 564 à 511 524 tirs.
    # On a donc retiré environ 9 000 lignes. La proportion de buts
    # a aussi baissé, de 0,0953 à 0,0932.
    print(X_train.shape, X_val.shape)
    print(y_train.mean(), y_val.mean())

    # Les NaN retirés représentent une partie importante des buts, 
    # donc des tirs plus dangereux que la moyenne. À noter comme 
    # limite et piste : remplacer les NaN plutôt que les supprimer.

    #preprocess = build_preprocess()
    #X_train_prep = preprocess.fit_transform(X_train)
    #X_val_prep = preprocess.transform(X_val)

    #print(X_train_prep.shape, X_val_prep.shape)
    # Check whether "distance" mean is close to 0 and standard deviation to 1
    #print(X_train_prep[:, 4].mean(), X_train_prep[:, 4].std())

    #mlp = MLPClassifier(
    #    hidden_layer_sizes=(32, 16),
    #    early_stopping=True,
    #    random_state=SEED
    #)
    #mlp.fit(X_train_prep, y_train)

    #mlp_params = {"hidden_layer_sizes" : (32, 16), "early_stopping" : True}
    #model, proba_val = train_and_log(
    #    "ML 32-16", mlp_params, X_train, X_val, y_train, y_val, ["Question6", "MLP", "first_try", "rebound_fixed"]
    #)
    #probas = {"MLP 32-16" : proba_val}
    #all_plot(y_val, probas, FIGURE_DIR, "q6_mlp")

    #search = tune_mlp(X_train, y_train)
    #print(search.best_params_)
    #print(-search.best_score_)

    #results = pd.DataFrame(search.cv_results_)
    #print(results[["params", "mean_test_score", "std_test_score"]])

    #first_params = {"hidden_layer_sizes": (32, 16), "early_stopping": True}
    #best_params = {"hidden_layer_sizes": (64, 32), "alpha": 0.01, "early_stopping": True}

    #first_model = build_model(**first_params)
    #first_model.fit(X_train, y_train)
    #prob_first = first_model.predict_proba(X_val)[:, 1]
    
    #best_model, prob_best = train_and_log(
    #    "MLP 64-32 alpha 0.01", best_params, X_train, X_val, y_train, y_val,
    #    ["Question6", "best_model", "MLP", "tuned", "rebound_fixed"]
    #)

    #probs = {"MLP 32-16": prob_first, "MLP 64-32 regle": prob_best}
    #all_plot(y_val, probs, FIGURE_DIR, "q6_mlp_tuned")

    #Xg_train, Xg_val, yg_train, yg_val = split_by_game(df, FEATURES)
    #print(Xg_train.shape, Xg_val.shape)
    #print(yg_train.mean(), yg_val.mean())

    #games_train = set(df.loc[Xg_train.index, "game_id"])
    #game_val = set(df.loc[Xg_val.index, "game_id"])
    #print(len(games_train), len(game_val), len(games_train & game_val))

    #best_param = {"hidden_layer_sizes" : (64, 32), "alpha": 0.01, "early_stopping": True}

    #model_game, prob_game = train_and_log(
    #    "MLP 64-32 split par match", best_param, Xg_train, Xg_val, yg_train, yg_val,
    #    ["Question6", "MLP", "tuned", "rebound_fixed", "best_model", "group_split"],
    #    split="by_game"
    #)

    #all_plot(yg_val, {"MLP 64-32 split par match": prob_game}, FIGURE_DIR, "q6_mlp_group")

    register_model("MLP_64-32_alpha_0.01", "mlp-best", ["question6", "best-mlp"])