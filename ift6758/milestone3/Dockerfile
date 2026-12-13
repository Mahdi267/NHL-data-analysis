# To build a container, you will use the docker build command
# https://docs.docker.com/reference/cli/docker/buildx/build/
#
#   docker build -t <IMAGE TAG> -f Dockerfile .
#


# https://docs.docker.com/reference/dockerfile/#from
# You shouldn't need to change this
FROM python:3.11-slim

# uv, to install your dependencies from pyproject.toml and uv.lock
# https://docs.astral.sh/uv/guides/integration/docker/
# You shouldn't need to change this
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# https://docs.docker.com/reference/dockerfile/#workdir
# Create and cd into /code as your working directory
WORKDIR /code


# The main docker commands you will find useful:
# 
# Copy a file or directory
# https://docs.docker.com/reference/dockerfile/#copy
#
#       COPY ./<SOURCE_DIR/FILE> ./<DOCKER_DIR/FILE>
#
# Run a shell command (tip: chain shell commands with && rather than multiple RUN commands)
# https://docs.docker.com/reference/dockerfile/#run
#
#       RUN <SHELL COMMAND>   
#
# Set an environment variable:
# https://docs.docker.com/reference/dockerfile/#env
#
#       ENV <ENV_VAR>=<DEFAULT>
#
# Expose a port
# https://docs.docker.com/reference/dockerfile/#expose
#
#       EXPOSE <PORT>
#
# Provide default command for executing container
# https://docs.docker.com/reference/dockerfile/#cmd
#
#       CMD <SHELL COMMAND>



COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

COPY ift6758 ./ift6758
RUN uv sync --locked --no-dev

ENV PATH="/code/.venv/bin:$PATH" \
    SERVING_URL=http://serving:8080

EXPOSE 8501

WORKDIR /code/ift6758/milestone3

# Allow Streamlit to listen on all network interfaces of the container
CMD ["streamlit", "run", "streamlit_app.py", "--server.port", "8501", "--server.address", "0.0.0.0"]
