#!/bin/bash
docker network create nhl-net 2>/dev/null || true
docker run -d --rm --name serving --network nhl-net -p 8080:8080 \
    -e WANDB_API_KEY="${WANDB_API_KEY}" ift6758/serving:latest
docker run --rm --name streamlit --network nhl-net -p 8501:8501 \
    -e SERVING_URL=http://serving:8080 ift6758/streamlit:latest