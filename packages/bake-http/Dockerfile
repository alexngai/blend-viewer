# Headless-Blender bake worker. Uploaded .blend files are untrusted input to a large C codebase,
# so give the container nothing worth stealing and cap what it can use, e.g.:
#
#   docker run -p 8787:8787 -e BAKE_TOKEN=... \
#     --read-only --tmpfs /tmp --memory 4g --pids-limit 256 \
#     --cap-drop ALL --security-opt no-new-privileges \
#     -v blend-bake-cache:/var/cache/blend-bake blend-bake
#
# Limits (env): MAX_UPLOAD_BYTES, MAX_GLB_BYTES, CACHE_MAX_BYTES, BAKE_TIMEOUT_MS,
# MAX_CONCURRENT_BAKES, MAX_QUEUED_BAKES, CORS_ORIGIN. See worker/server.mjs for defaults.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    blender \
    python3-numpy \
    nodejs \
    ca-certificates \
  && rm -rf /var/lib/apt/lists/*

RUN useradd --system --home-dir /nonexistent --shell /usr/sbin/nologin bake \
  && mkdir -p /var/cache/blend-bake \
  && chown bake /var/cache/blend-bake

WORKDIR /app
COPY worker/ /app/worker/

ENV PORT=8787
ENV CACHE_DIR=/var/cache/blend-bake
USER bake

EXPOSE 8787
CMD ["node", "/app/worker/server.mjs"]
