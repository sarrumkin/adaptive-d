FROM python:3.10-slim-bookworm@sha256:5be5aaecb962a41567bc8041f1e9e3432cb085b037fe057f9a562630b2e4b370 AS python-base
FROM python-base AS psutil-wheel
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
    && python -m pip wheel --no-cache-dir --no-deps --wheel-dir=/wheels psutil==5.9.5

FROM python-base
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg \
    PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba \
    HOME=/tmp LANG=C.UTF-8
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 libgomp1 procps \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-code.txt /opt/requirements-code.txt
COPY requirements-math.txt /opt/requirements-math.txt
COPY --from=psutil-wheel /wheels /opt/wheels
RUN pip install --no-cache-dir --find-links=/opt/wheels -r /opt/requirements-code.txt \
    && python -m venv /opt/math \
    && /opt/math/bin/pip install --no-cache-dir -r /opt/requirements-math.txt
COPY bigcodebench/bigcodebench /opt/code/bigcodebench
COPY polymath/eval /opt/polymath
COPY worker.py /opt/worker.py
ENV PYTHONPATH=/opt/code:/opt/polymath
WORKDIR /tmp
USER 65534:65534
