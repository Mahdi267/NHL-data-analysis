# This short file was made with the help of Claude to evaluate 
# 
import pandas as pd
from ift6758.milestone2.models.data import PREDICTIONS_DIR
from ift6758.milestone2.models.train_baselines import FIGURE_DIR
from ift6758.milestone2.models.plot import all_plot

MODEL_NAMES = ["LR_distance", "LR_angle", "LR_distance_plus_angle"]

def combine_predictions(game_type, model_names=MODEL_NAMES):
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
    for game_type in ["02", "03"]:
        merged = combine_predictions(game_type)
        print(game_type, merged.shape, merged.duplicated(["game_id", "event_id"]).sum())

        probas = {name: merged[name] for name in MODEL_NAMES}
        all_plot(merged["is_goal"], probas, FIGURE_DIR, f"q7_test_{game_type}")
