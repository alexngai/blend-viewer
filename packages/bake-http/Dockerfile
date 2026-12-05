FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    blender \
    python3-numpy \
    nodejs \
    ca-certificates \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY worker/ /app/worker/

ENV PORT=8787
ENV CACHE_DIR=/var/cache/blend-bake
RUN mkdir -p /var/cache/blend-bake

EXPOSE 8787
CMD ["node", "/app/worker/server.mjs"]
