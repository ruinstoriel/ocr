FROM ghcr.io/prefix-dev/pixi:0.81.0 AS dependencies

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY pixi.toml pixi.lock ./
COPY pt  ./pt
RUN pixi install --locked

FROM dependencies AS runtime

COPY VERSION ./VERSION
COPY src ./src


ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["pixi", "run", "serve-container"]
