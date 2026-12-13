import json
import numpy as np
import requests
import pandas as pd
import logging




logger = logging.getLogger(__name__)


class ServingClient:
    # 8080 pour macos car 5000 est occupé
    def __init__(self, ip: str = "0.0.0.0", port: int = 8080, features=None, base_url: str = None):
        self.base_url = base_url or f"http://{ip}:{port}"
        logger.info(f"Initializing client; base URL: {self.base_url}")

        if features is None:
            features = ["distance","angle"]
        self.features = features

        # any other potential initialization

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Formats the inputs into an appropriate payload for a POST request, and queries the
        prediction service. Retrieves the response from the server, and processes it back into a
        dataframe that corresponds index-wise to the input dataframe.
        
        Args:
            X (Dataframe): Input dataframe to submit to the prediction service.
        """

        try:
            #Keep model columns, then dataframe -> json -> dict for payload
            resultat = X.copy()
            payload = json.loads(X[self.features].to_json())
            r = requests.post(f"{self.base_url}/predict",json=payload,timeout=60)
            # If r is error 
            r.raise_for_status()
            logger.info(r.json())
            # Récupère la colonne prediction de r sous frome de json (car r est response, pas un dic)
            prediction = r.json()["predictions"]
            # on retourne le dataframe avec une noucelle colonne qui contient proba et qui est dans le même ordre que X d'origine.
            resultat["goal_proba"] = X.index.astype(str).map(prediction)
            return resultat

        # If timeout expires or error in request.post or HTTPerror from raisestatus()
        except requests.exceptions.RequestException as e:
            message = e
            logger.error(message)
            X["goal_proba"] = np.nan
            return X

    def logs(self) -> dict:
        """Get server logs"""
        try:
            r = requests.get(f"{self.base_url}/logs",timeout=10)
            logger.info(r.json())
            return r.json()
        # If timeout expires or error in request.get
        except requests.exceptions.RequestException as e:
            message = e
            logger.error(message)
            return {"success": False, "message": message, "logs": []}
            

    def download_registry_model(self, workspace: str, model: str, version: str) -> dict:
        """
        Triggers a "model swap" in the service; the workspace, model, and model version are
        specified and the service looks for this model in the model registry and tries to
        download it. 

        See more here:

            https://docs.coreweave.com/products/registry/download_use_artifact
        
        Args:
            workspace (str): The Wandb workspace
            model (str): The model in the Wandb registry to download
            version (str): The model version to download
        """
        try:
            r = requests.post(f"{self.base_url}/download_registry_model", json={"workspace": workspace, "model": model, "version": version},timeout=30)
            logger.info(r.json())
            return r.json()
        # If timeout expires or error in request.porst
        except requests.exceptions.RequestException as e:
            message = e
            logger.error(message)
            return {"success": False, "message": message}
