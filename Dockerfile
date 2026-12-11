# DVT monitor image: the monitor (monitor/dvt_monitor.py) runs suites of DVT
# checks and notifies via Apprise; DVT is installed from this repo's source.
#
#   docker run IMAGE /suites/sales.yaml                         # run a suite
#   docker run --entrypoint data-validation IMAGE connections list   # plain DVT
#
# Single-stage build into the image's system Python, run as a nonroot user.
# --no-cache keeps uv's build cache out of the image.

FROM ghcr.io/astral-sh/uv:python3.12-trixie-slim

RUN useradd --uid 65532 --create-home --shell /usr/sbin/nologin nonroot

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

COPY . /app

RUN uv pip install --system --no-cache . -r monitor/requirements.txt

USER nonroot

ENV PYTHONUNBUFFERED=1

ENTRYPOINT ["python", "/app/monitor/dvt_monitor.py"]
