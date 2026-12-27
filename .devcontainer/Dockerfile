# DS 776 student environment.
#
# CPU-only PyTorch on purpose. No CUDA wheels, no driver matching, no 2.5 GB of
# nvidia-* packages -- which removes the single worst part of a local install and
# costs nothing, because every GPU job in this course is submitted rather than run
# in the container. If you have your own NVIDIA card, see SETUP.md path A: a native
# install will use it and is simpler than passing a GPU into Docker.

FROM mcr.microsoft.com/devcontainers/python:3.11-bookworm

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/vscode/.cache/huggingface

# Dependencies are baked into the IMAGE, not installed on first start. A
# Codespace or a rebuilt container then opens ready to use instead of spending
# four minutes resolving wheels while the student watches.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r /tmp/requirements.txt \
 && rm /tmp/requirements.txt

# The job-submission client, VENDORED into the course repo rather than pulled
# from a separate package. One clone gets everything, there is no second repo to
# keep in sync with the lessons that import it, and nothing has to be published
# to PyPI before the term starts. The source stays readable in ds776_jobs/.
COPY ds776_jobs /tmp/ds776_jobs
RUN pip install --no-cache-dir /tmp/ds776_jobs && rm -rf /tmp/ds776_jobs

# Create the model-cache directory and give it to vscode BEFORE the volume is
# mounted over it. A named Docker volume is created root-owned, and this
# container runs as vscode, so the first write to the cache failed with
# PermissionError -- which killed the whole Codespace (see devcontainer.json).
RUN mkdir -p /home/vscode/.cache/huggingface \
 && chown -R vscode:vscode /home/vscode/.cache

USER vscode
