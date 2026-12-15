#!/bin/bash
docker build -t ift6758/serving:latest -f ift6758/milestone3/Dockerfile.serving .
docker build -t ift6758/streamlit:latest -f ift6758/milestone3/Dockerfile .