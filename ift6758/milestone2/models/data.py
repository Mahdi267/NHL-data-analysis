from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from ift6758.milestone2.src.data_engineering import build_dataset_q2, build_dataset_q4

# AI solution to assure the following functions work from any directory
REPO_ROOT = Path(__file__).resolve().parents[3]
FEATURES_PATH = REPO_ROOT / "ift6758" / "milestone2" / "train_basic.pkl"
TRAIN_SEASONS = [2016, 2017, 2018, 2019, 2020, 2021, 2022]


def load_features(path=FEATURES_PATH, seasons=TRAIN_SEASONS, game_type ="02", reload = False) -> pd.DataFrame:
    """
    Function to download or load dataset for the desired seasons and game_type, and convert event_type to bool
    :param path: path of the downloaded dataset/where the dataset should be saved
    :param seasons: list of seasons years (ex: [2021] for the 2021-2022 season)
    :param game_type: "02" for regular season games or "03" for playoff games
    :param reload: (bool) True to re-download the dataset, False to reuse the previously saved dataset (if existing)
    :return:
    """
    path = Path(path)

    # Load the dataset if it already exists
    if path.exists() and reload == False:
        df = pd.read_pickle(path)
    else:
        # Build and save the dataset if it does not exist
        df = build_dataset_q4(seasons, game_type=game_type)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(path)

    # Convert the goal events into 0 and 1
    df["is_goal"] = (df["event_type"] == "goal").astype(int)
    return df


def split_data_train(
    df_data: pd.DataFrame,
    features: list,
    validation_size: float = 0.2,
    seed: int = 42
):
    """
    splits data into training and validation sets
    :param df_data: dataframe of data to split
    :param features: features to keep in the dataset
    :param validation_size: proportion of the dataset that will be used for validation
    :param seed: seed for reploductibility
    :return:
    """
    # Remove rows with missing features from features list
    df = df_data.dropna(subset=features)

    # Split the data into training and validation sets
    return train_test_split(
        df[features],
        df["is_goal"],
        test_size=validation_size,
        stratify=df["is_goal"],
        random_state=seed,
    )