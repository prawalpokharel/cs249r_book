# Runware container app for part C. Built by Runware from the launcher's archive,
# with this file and container.yaml at the archive root. The base image is pinned
# by digest and must match plan.json's container.base_image.
FROM nvidia/cuda:12.9.1-devel-ubuntu24.04@sha256:020bc241a628776338f4d4053fed4c38f6f7f3d7eb5919fecb8de313bb8ba47c

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLSYSIM_C_PREFIX=/opt/mlsysim-c \
    MLSYSIM_C_BABELSTREAM=/opt/mlsysim-c/babelstream \
    PORT=8080 \
    HOME=/tmp

# setup.sh needs only these two, so the slow environment build is cached
# separately from the measurement code.
COPY container/setup.sh container/requirements.lock /opt/mlsysim-c/kernels/container/
RUN sh /opt/mlsysim-c/kernels/container/setup.sh /opt/mlsysim-c/kernels \
    && ln -sf /usr/bin/python3.12 /usr/local/bin/python

COPY grid.py plan.json /opt/mlsysim-c/kernels/
COPY suite /opt/mlsysim-c/kernels/suite
COPY container /opt/mlsysim-c/kernels/container

# Runware starts the worker as the image's USER, and its runtime looks that user up
# by name (getpass.getuser). The 2026-12-19 pilot crashed at start on "getpwuid():
# uid not found: 10001", so the UID gets a passwd entry. The build leaves /tmp/.cache
# owned by root, so HOME moves to a folder this user owns.
RUN useradd --uid 10001 --user-group --create-home --home-dir /home/mlsysim --shell /usr/sbin/nologin mlsysim
ENV HOME=/home/mlsysim \
    USER=mlsysim \
    LOGNAME=mlsysim

WORKDIR /opt/mlsysim-c/kernels
USER 10001
EXPOSE 8080
CMD ["/opt/mlsysim-c/venv/bin/python", "-m", "suite.server"]
