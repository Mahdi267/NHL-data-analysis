# Code for the task 6

import wandb
import joblib
from sklearn.neighbors import KNeighborsClassifier

from ift6758.milestone2.models.data import load_features, split_data_train, REPO_ROOT, TRAIN_SEASONS
from ift6758.milestone2.models.plot import all_plot
from ift6758.milestone2.models.train_baselines import FIGURE_DIR, MODEL_DIR, WANDB_ENTITY, WANDB_PROJECT
from ift6758.milestone2.src.data_wandb import evaluate
from ift6758.milestone2.models.train_decision_tree import FEATURES, SEED, VALIDATION_SIZE

import matplotlib.pyplot as plt


from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectPercentile, chi2
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import make_column_selector as selector



def knn(X_train, X_val, y_train, y_val, features, name):

    # code modified from sklearn documentation example
    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            #("selector", SelectPercentile(chi2, percentile=50)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, selector(dtype_exclude="object")),
            ("cat", categorical_transformer, selector(dtype_include="object")),
        ]
    )
    clf = Pipeline(
        steps=[("preprocessor", preprocessor), ("classifier", KNeighborsClassifier())]
    )



    # Wandb setup
    name = name
    config = {
        "model": "knn",
        "training_size": len(X_train),
        "validation_ratio": VALIDATION_SIZE,
        "features": features,
        "seasons": TRAIN_SEASONS,
        "game_type": "02",  # regular season
        "seed": SEED,
        "dataset": "build_dataset_q4",
        "k": 5
    }
    # Set up tags for specific run
    tags = ["Question6", "knn"]
    # run wandb for that run
    run = wandb.init(
        entity=WANDB_ENTITY, project=WANDB_PROJECT, name=name, tags=tags, config=config
    )

    clf.fit(X_train, y_train)
    knn_probas = clf.predict_proba(X_val)
    probas = {name:knn_probas[:,1]}

    all_plot(y_val, probas, FIGURE_DIR, name)

    #run.log({"accuracy": accuracy_score(y_val,probas[name])})

    # sending figures and metrics to wandb:

    metrics = {
            **evaluate(clf,X_train,y_train,prefix="train"), # ** pour accomoder d'autre métrique au besoin
            **evaluate(clf, X_val, y_val, prefix="val"),
        }
    new_name = name.replace(" ", "_").replace("=", "")
    figures = all_plot(y_val, probas, out_dir=FIGURE_DIR, prefix=new_name)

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

    # Save the model on disk, then upload it as a wandb artifact
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / f"{name.replace(' ', '_').replace('+', 'plus')}.joblib"
    joblib.dump(clf, model_path)
    run.log_artifact(model_path, name=model_path.stem, type="model")
    # End run and ready for next run
    run.finish()



if __name__ == "__main__" :
    df = load_features()

    print(df.columns)

    features = ['period', 'period_type', 'time_in_period', 'x_coord', 'y_coord',
                'shot_type', 'home_defending_side', 'empty_net', 'distance', 'angle',
                'home_skaters', 'away_skaters', 'num_adv_seconds', 'last_event_type',
                'last_x_coord', 'last_y_coord', 'time_from_last', 'distance_from_last',
                'rebound', 'change_angle', 'speed', 'is_goal']  # 'event_type',
    # reduced_features = ['x_coord', 'y_coord', 'distance', 'angle', 'rebound', 'empty_net', 'speed', 'num_adv_seconds']
    # features = reduced_features #['x_coord', 'y_coord', 'distance', 'angle']

    # keep only features and empty net
    # df = df[features]

    # split into training and validation sets:
    X_train, X_val, y_train, y_val = split_data_train(df, features, seed=SEED, validation_size=VALIDATION_SIZE)
    print(X_train.columns)

    name = "KNN_basic"

    knn(X_train, X_val, y_train, y_val, features, name)