import wandb
import xgboost as xgb
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from ift6758.milestone2.models.data import load_features, split_data_train, REPO_ROOT, TRAIN_SEASONS
from ift6758.milestone2.models.train_baselines import SEED,VALIDATION_SIZE, WANDB_ENTITY, WANDB_PROJECT, MODEL_DIR, FIGURE_DIR
from ift6758.milestone2.models.plot import roc_plot, goal_rate_plot, cumulative_goals_plot, plot_calibration
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

best_params = {
    "learning_rate": 0.03,
    "max_depth": 7,
    "n_estimators": 300,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 10,
}

def question1(df):
    #same dataset using only distance and angle features
    X_train, X_val, y_train, y_val = split_data_train(df, ['distance','angle'], seed=SEED, validation_size=VALIDATION_SIZE)

    name = "XGBoost distance + angle"
    config = {
        "model": "XGBoost",
        "training_size": len(X_train),
        "validation_ratio": VALIDATION_SIZE,
        "features": ["distance", "angle"],
        "seasons": TRAIN_SEASONS,
        "game_type": "02",  # regular season
        "seed": SEED,
        "dataset": "build_dataset_q4",
    }
    # Set up tags for specific run
    tags = ["Question5.1", "XGBoost", "distance&angle_combination"]
    # run wandb for that run
    run = wandb.init(
        entity=WANDB_ENTITY, project=WANDB_PROJECT, name=name, tags=tags, config=config
    )

    # Train
    clf = xgb.XGBClassifier()
    clf.fit(X_train, y_train)

    # Make predictions on the validation set
    probas = {}
    probas['XGBoost baseline'] = clf.predict_proba(X_val)[:, -1]

    # Save the model on disk, then upload it as a wandb artifact
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / f"{name.replace(' ', '_').replace('+', 'plus')}.joblib"
    joblib.dump(clf, model_path)
    run.log_artifact(model_path, name=model_path.stem, type="model")

    # Metrics on the validation set
    p = probas["XGBoost baseline"]
    run.log(
        {
            "val_auc": roc_auc_score(y_val, p),
            "val_log_loss": log_loss(y_val, p),
            "val_brier": brier_score_loss(y_val, p),
        }
    )
    
    # End run and ready for next run
    run.finish()
    
    roc = roc_plot(y_val,probas)
    
    goal = goal_rate_plot(y_val,probas)

    cumulative = cumulative_goals_plot(y_val,probas)

    calibration = plot_calibration(y_val,probas)

    return roc, goal, cumulative, calibration

def question2(df,roc,goal,cumulative,calibration):
    # train using all features created in task 4 and hyperparameters tuning
    features = ['game_seconds','period','x_coord','y_coord','distance','angle',
                'shot_type','last_event_type','last_x_coord','last_y_coord',
                'time_from_last','distance_from_last','rebound','change_angle','speed']
    X_train, X_val, y_train, y_val = split_data_train(df, features, seed=SEED, validation_size=VALIDATION_SIZE)

    X_train['shot_type'] = X_train['shot_type'].astype('category')
    X_train['last_event_type'] = X_train['last_event_type'].astype('category')

    X_val['shot_type'] = X_val['shot_type'].astype('category')
    X_val['last_event_type'] = X_val['last_event_type'].astype('category')

    
    name = "XGBoost hyperparameter tuning"
    config = {
        "model": "XGBoost",
        "training_size": len(X_train),
        "validation_ratio": VALIDATION_SIZE,
        "features": features,
        "seasons": TRAIN_SEASONS,
        "game_type": "02",  # regular season
        "seed": SEED,
        "dataset": "build_dataset_q4",
        **best_params,
    }
    # Set up tags for specific run
    tags = ["Question5.2", "XGBoost", "hyperparameter_tuning", "all_features"]
    # run wandb for that run
    run = wandb.init(
        entity=WANDB_ENTITY, project=WANDB_PROJECT, name=name, tags=tags, config=config
    )

    # Train
    clf = xgb.XGBClassifier(enable_categorical = True,random_state=SEED, learning_rate = 0.1, max_depth = 7, subsample=1.0)
    clf.fit(X_train, y_train)

    # Make predictions on the validation set
    probas = {}
    probas['XGBoost hyperparameter tuning'] = clf.predict_proba(X_val)[:, -1]

    # Save the model on disk, then upload it as a wandb artifact
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / f"{name.replace(' ', '_').replace('+', 'plus')}.joblib"
    joblib.dump(clf, model_path)
    run.log_artifact(model_path, name=model_path.stem, type="model")
    # Metrics on the validation set
    p = probas["XGBoost hyperparameter tuning"]
    run.log(
        {
            "val_auc": roc_auc_score(y_val, p),
            "val_log_loss": log_loss(y_val, p),
            "val_brier": brier_score_loss(y_val, p),
        }
    )

    # End run and ready for next run
    run.finish()

    roc = roc_plot(y_val,probas,roc)

    goal = goal_rate_plot(y_val,probas,ax=goal)

    cumulative = cumulative_goals_plot(y_val,probas,cumulative)

    calibration = plot_calibration(y_val,probas,ax=calibration)

    return roc,goal,cumulative,calibration

def encoding(df_train,df_val):
    """
    Function to transform categorical features using One Hot Encoding.
    The categorial features are 'shot_type' and 'last_event_type'.

    param:
        df_train (pd.DataFrame) : training set
        df_val (pd.DataFrame) : validation set

    return:
        the training and validation set with the one hot encoding
    """
    #Shot type column
    enc_shot = OneHotEncoder()

    sub = pd.DataFrame(df_train['shot_type'],columns=['shot_type'])
    enc_shot.fit(sub)
    cols = enc_shot.categories_

    sub_train = pd.DataFrame(enc_shot.transform(sub).toarray(),columns=cols[0])
    sub_train.index = df_train.index

    val_shot = pd.DataFrame(df_val['shot_type'],columns=['shot_type'])
    sub_val = pd.DataFrame(enc_shot.transform(val_shot).toarray(),columns=cols[0])
    sub_val.index = df_val.index

    shot_type_train = sub_train
    shot_type_val = sub_val

    #Last event type column
    enc_event = OneHotEncoder()

    sub = pd.DataFrame(df_train['last_event_type'],columns=['last_event_type'])
    enc_event.fit(sub)
    cols = enc_event.categories_

    sub_train = pd.DataFrame(enc_event.transform(sub).toarray(),columns=cols[0])
    sub_train.index = df_train.index

    val_event = pd.DataFrame(df_val['last_event_type'],columns=['last_event_type'])
    sub_val = pd.DataFrame(enc_event.transform(val_event).toarray(),columns=cols[0])
    sub_val.index = df_val.index

    last_event_type_train = sub_train
    last_event_type_val = sub_val

    #Rebuild the train and val dataframe with the one-hot encoded columns
    cols = df_train.columns
    cols = cols.append(shot_type_train.columns)
    cols = cols.append(last_event_type_train.columns)

    train = pd.concat([df_train,shot_type_train,last_event_type_train],axis=1)
    train.columns = cols
    train = train.drop(columns=['shot_type','last_event_type'])

    val = pd.concat([df_val,shot_type_val,last_event_type_val],axis=1)
    val.columns = cols
    val = val.drop(columns=['shot_type','last_event_type'])
    
    return train, val

def question3(df,roc,goal,cumulative,calibration):
    features = ['game_seconds','period','x_coord','y_coord','distance','angle',
                    'shot_type','last_event_type','last_x_coord','last_y_coord',
                    'time_from_last','distance_from_last','rebound','change_angle','speed']
    X_train, X_val, y_train, y_val = split_data_train(df, features, seed=SEED, validation_size=VALIDATION_SIZE)

    X_train, X_val = encoding(X_train,X_val)

    # Feature selection
    selection = ['game_seconds', 'period', 'distance', 'angle',
       'time_from_last', 'distance_from_last', 'rebound', 'speed', 'backhand',
       'bat', 'deflected', 'slap', 'snap', 'tip-in', 'wrap-around', 'wrist',
       'faceoff', 'giveaway', 'hit', 'missed-shot','change_angle']
    X_train = X_train[selection]
    X_val = X_val[selection]

    name = "XGBoost feature selection"
    config = {
        "model": "XGBoost",
        "training_size": len(X_train),
        "validation_ratio": VALIDATION_SIZE,
        "features": selection,
        "seasons": TRAIN_SEASONS,
        "game_type": "02",  # regular season
        "seed": SEED,
        "dataset": "build_dataset_q4",
        **best_params
    }
    # Set up tags for specific run
    tags = ["Question5.3", "XGBoost", "feature_selection"]
    # run wandb for that run
    run = wandb.init(
        entity=WANDB_ENTITY, project=WANDB_PROJECT, name=name, tags=tags, config=config
    )

    # Train
    clf = xgb.XGBClassifier(enable_categorical = True,random_state=SEED, learning_rate = 0.1, max_depth = 7, subsample=1.0)
    clf.fit(X_train, y_train)

    # Make predictions on the validation set
    probas = {}
    probas['XGBoost feature selection'] = clf.predict_proba(X_val)[:, -1]

    # Save the model on disk, then upload it as a wandb artifact
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / f"{name.replace(' ', '_').replace('+', 'plus')}.joblib"
    joblib.dump(clf, model_path)
    run.log_artifact(model_path, name=model_path.stem, type="model")
    # End run and ready for next run
    p = probas['XGBoost feature selection']

    # Metrics on the validation set
    run.log({
        "val_auc": roc_auc_score(y_val, p),
        "val_log_loss": log_loss(y_val, p),
        "val_brier": brier_score_loss(y_val, p),
    })
    run.finish()

    # Figures with all results
    roc = roc_plot(y_val,probas,roc)
    roc_plt = roc.get_figure()
    roc_plt.savefig(FIGURE_DIR / "XGBoost_roc.png", dpi=150)

    goal = goal_rate_plot(y_val,probas,ax=goal)
    goal_plt = goal.get_figure()
    goal_plt.savefig(FIGURE_DIR / "XGBoost_goal_rate.png", dpi=150)

    cumulative = cumulative_goals_plot(y_val,probas,cumulative)
    cumulative_plt = cumulative.get_figure()
    cumulative_plt.savefig(FIGURE_DIR / "XGBoost_cumulative_goals.png", dpi=150)

    calibration = plot_calibration(y_val,probas,ax=calibration)
    calibration_plt = calibration.get_figure()
    calibration_plt.savefig(FIGURE_DIR / "XGBoost_calibration.png", dpi=150)

    return

if __name__ == "__main__":
    features_df = load_features()
  
    roc,goal,cumulative,calibration = question1(features_df)
    roc,goal,cumulative,calibration = question2(features_df,roc,goal,cumulative,calibration)
    question3(features_df,roc,goal,cumulative,calibration)
    