"""
If you are in the same directory as this file (app.py), you can run run the app using gunicorn:
    
    $ gunicorn --bind 0.0.0.0:<PORT> app:app

gunicorn can be installed via:

    $ uv add gunicorn

"""
import os
import logging
from pathlib import Path

import joblib
import pandas as pd
import wandb
from flask import Flask, jsonify, request


LOG_FILE = os.environ.get("FLASK_LOG", "flask.log")
REPO_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = Path(os.environ.get("MODELS_DIR", REPO_ROOT / "models"))

# This is for the default model if wewant to instaure that in docker
DEFAULT_WORKSPACE = os.environ.get("DEFAULT_WORKSPACE")
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL")
DEFAULT_VERSION = os.environ.get("DEFAULT_VERSION", "v0")

app = Flask(__name__)

# Any initialization before the first request (e.g. load model, setup logging handler, etc.)
# goes here: this code runs once, when the app starts.


# Ligne original avec un format pour l'heure et le niveau
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

logger = app.logger
current_model = None        # Initialise current loaded mdel
current_model_name = None   #And its name for logs


def _local_dir(workspace: str, model: str, version: str) -> Path:
    """Define local cache folder for model

    :param workspace
    :param model
    :param version

    :return Path

    """
    return MODELS_DIR / workspace.replace("/", "__") / f"{model}_{version}"

def _find_model_file(folder: Path):
    """Returns fisrt .joblibs found or None if folder empty

    param: folder

    :return
    """
    # If the folder doesn't exist
    if not folder.exists():
        return None
    # returns all joblib files in folder
    files = list(folder.rglob("*.joblib"))
    if files:
        # returns first file form file list
        return files[0]
    return None

def load_model(workspace: str, model: str, version: str):
    """
    Loads model (from wandb if necessary). Only replace current model if extraction successful.

    :param workspace:
    :param model:
    :param version:
    :return: tuple: (succes: bool, message: str)
    """

    global current_model, current_model_name
    name = f"{workspace}/{model}"
    # Check in model folder for existing folder
    folder = _local_dir(workspace, model, version)
    model_file = _find_model_file(folder)

    # Model download
    if model_file is not None:
        logger.info(f"{name} model already in workspace : {model_file}")
    else:
        logger.info(f"{name} model could not be found, fetching from Wandb...")
        try:
            api = wandb.Api()  # Gets WANDB_API_KEY from environnement

            collections = api.registries(
                organization="jean-christophe-forget-universit-de-montr-al-org",
                filter={"name": workspace}
            ).collections(filter={"name": model})

            collection = next(iter(collections), None)

            artifact = next(
                (a for a in collection.artifacts() if a.version == version or version in a.aliases),
                None,
            )
            artifact.download(root=str(folder)) # And downloads it in workspace folder
        except Exception as e:
            msg = f"{name} download failed: {e}. Current model : {current_model_name}"
            logger.error(msg)
            return False, msg
        # After download, we check for model in workspace model folder again
        model_file = _find_model_file(folder)
        if model_file is None:
            msg = f"No .joblib file in {name} artifact. Current model : {current_model_name}"
            logger.error(msg)
            return False, msg
    # Model loading
    try:
        new_model = joblib.load(model_file)
    except Exception as e:
        msg = f"{model_file} could not be loaded: {e}. Current model : {current_model_name}"
        logger.error(msg)
        return False, msg

    logger.info(f"Model change : {current_model_name} -> {name}")
    current_model, current_model_name = new_model, name
    return True, f"Current model : {name}"


# Default model at intialisation, error if not existing
if DEFAULT_WORKSPACE and DEFAULT_MODEL:
    load_model(DEFAULT_WORKSPACE, DEFAULT_MODEL, DEFAULT_VERSION)
else:
    logger.warning("Aucun modèle par défaut configuré; appelez /download_registry_model.")




@app.route("/logs", methods=["GET"])
def logs():
    """Reads data from the log file and returns them as the response
    
    :return:
    """
    try:
        with open(LOG_FILE, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except FileNotFoundError:
        lines = []
    response = {"logs": lines}
    return jsonify(response)


# Test pour comprendre flask
@app.route("/hello", methods=["GET"])
def hello():
    logger.info("This is a test")
    return jsonify({"message": "Bonjour!"})


@app.route("/echo", methods=["POST"])
def echo():
    json = request.get_json()
    return jsonify({"données": json})


@app.route("/download_registry_model", methods=["POST"])
def download_registry_model():
    """
    Handles POST requests made to http://IP_ADDRESS:PORT/download_registry_model

    The Wandb API key should be retrieved from the ${WANDB_API_KEY} environment variable.

    Recommend (but not required) json with the schema:

        {
            workspace: (required),
            model: (required),
            version: (required),
            ... (other fields if needed) ...
        }
    
    """

    # Get POST json data. We send empty dictionnary if get_json(silent=True) returns None
    data = request.get_json(silent=True) or {}
    logger.info(f"/download_registry_model request: {data}")
    # We identify missing information from json fetch
    missing = [k for k in ("workspace", "model", "version") if not data.get(k)]
    if missing:
        msg = f"Missing values : {missing}"
        logger.warning(msg)
        return jsonify(
            {"success": False, "message": msg, "current_model": current_model_name}
        ), 400
    # If all is good, proceed with model loading
    success, msg = load_model(data["workspace"], data["model"], data["version"])
    response = {"success": success, "message": msg, "current_model": current_model_name}

    logger.info(response)
    return jsonify(response)



@app.route("/predict", methods=["POST"])
def predict():
    """
    Handles POST requests made to http://IP_ADDRESS:PORT/predict

    Returns predictions
    """
    

    # Get POST json data
    data = request.get_json(silent=True)
    # Handle missing model
    if current_model is None:
        logger.error("No model loaded for prediction.")
        return jsonify({"error": "No model loaded"}), 503
    # Handle missing data
    if not data:
        logger.warning("No data for prediction request.")
        return jsonify({"error": "No data received"}), 400

    try:
        X = pd.DataFrame(data)
        # Claude suggestion to maintain ordered Dataframe columns
        if hasattr(current_model, "feature_names_in_"):
            X = X[list(current_model.feature_names_in_)]
        # make prediction with model
        proba = current_model.predict_proba(X)[:, 1]
    except Exception as e:
        logger.error(f"Prediction error with {current_model_name} : {e}")
        return jsonify({"error": str(e)}), 400

    logger.info(f"{len(X)} predcitions by {current_model_name}")
    response = {
            "model": current_model_name,
            "predictions": dict(zip(X.index.astype(str), proba.tolist())),
        }
    logger.info(response)

    return jsonify(response)
    

