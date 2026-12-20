# fcicube: MTG FCI L1c -> Zarr v3 datacube ingester
#   docker build -t fcicube .
#   docker run --rm -e EUMETSAT_CONSUMER_KEY -e EUMETSAT_CONSUMER_SECRET -v $PWD/data:/data fcicube \
#       watch --store /data/europe.zarr --once
FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip wheel --no-cache-dir --wheel-dir /wheels ".[all]"

FROM python:3.12-slim
LABEL org.opencontainers.image.title="fcicube" \
      org.opencontainers.image.description="MTG FCI Level-1c into cloud-optimized Zarr v3 datacubes, with scheduled ingest" \
      org.opencontainers.image.source="https://github.com/mixstam1821/fcicube" \
      org.opencontainers.image.licenses="MIT"
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir --no-index --find-links /wheels fcicube[all] && rm -rf /wheels \
    && useradd --create-home --uid 1000 fcicube && mkdir -p /data /cache && chown fcicube /data /cache
USER fcicube
WORKDIR /home/fcicube
ENV PYTHONUNBUFFERED=1 \
    TMPDIR=/cache
VOLUME ["/data", "/cache"]
HEALTHCHECK NONE
ENTRYPOINT ["fcicube"]
CMD ["--help"]
