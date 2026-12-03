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



def knn(X_train, X_val, y_train, y_val, features, name, k=5):
    """
    trains a KNN and saves the run to wandb
    :param X_train: training features
    :param X_val: validation features
    :param y_train: training labels
    :param y_val:  validation labels
    :param features: features to include in model
    :param name:  name of the model
    :param k: number of neighbors to use
    :return: the model and validation predictions
    """

    # pipeline and feature transformer
    # code modified from sklearn documentation example
    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )  # transforms numerical features and applies standard scaler

    categorical_transformer = Pipeline(
        steps=[
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )  # one hot encoding of non-numeric features

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, selector(dtype_exclude="object")),
            ("cat", categorical_transformer, selector(dtype_include="object")),
        ]
    )
    clf = Pipeline(
        steps=[("preprocessor", preprocessor), ("classifier", KNeighborsClassifier(n_neighbors=k))]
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
        "k": k
    }
    # Set up tags for specific run
    tags = ["Question6", "knn"]
    # run wandb for that run
    with wandb.init(
        entity=WANDB_ENTITY, project=WANDB_PROJECT, name=name, tags=tags, config=config
    ) as run:  # ends the run automatically at the end of the code block

        #  predicting the validation probabilites
        clf.fit(X_train, y_train)
        knn_probas = clf.predict_proba(X_val)
        probas = {name:knn_probas[:,1]}

        # creating figures and metrics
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
        """MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODEL_DIR / f"{name.replace(' ', '_').replace('+', 'plus')}.joblib"
        joblib.dump(clf, model_path)
        run.log_artifact(model_path, name=model_path.stem, type="model")"""

    return clf, probas



if __name__ == "__main__" :

    # load dataframe
    df = load_features()

    # split into training and validation sets:
    X_train, X_val, y_train, y_val = split_data_train(df, FEATURES, seed=SEED, validation_size=VALIDATION_SIZE)

    k = 5  # number of neighbors for knn
    name = "KNN_test"  # name of the run on wandb

    # create model:
    knn(X_train, X_val, y_train, y_val, FEATURES, name, k)