# The public demo: the engine, the MiniLM weights and the web page, on CPU. Written for a Hugging Face
# Space (only this folder is uploaded there) and also works on any host that builds a Dockerfile, like Render.
# The code comes from GitHub at REF, so the Space runs exactly what is in the repository.
ARG REF=main

# ---- build: compile the engine, export the weights, fill the embedding cache
FROM python:3.12-slim AS build
ARG REF
# Render passes the commit it is building. Naming it below makes a new commit fetch the code again, instead of
# reusing a cached copy of the old one.
ARG RENDER_GIT_COMMIT=none
RUN apt-get update && apt-get install -y --no-install-recommends g++ make git ca-certificates && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir transformers numpy huggingface_hub
WORKDIR /src
RUN echo "building $REF at $RENDER_GIT_COMMIT" && git clone --depth 1 --branch "$REF" https://github.com/noorhusaan302-png/Resume-Matcher-Engine.git .
RUN make engine
# PyTorch is only used here, once, to write minilm.bin. The image that runs has no PyTorch in it.
RUN python scripts/export_minilm.py && python scripts/verify_minilm.py
# Embedding 1,400 job posts takes minutes on a small CPU. Doing it here once means a restart of the
# Space has the list loaded in seconds. If the list cannot be reached now, the build still goes through
# and the list is embedded on the first start.
RUN sh deploy/huggingface/warm_cache.sh || echo "cache not warmed: the first start will embed the list"
# Only what the server reads when it runs.
RUN mkdir /out && cp -r engine minilm.bin minilm_vocab.txt scorer.txt demo.html tools /out/ && \
    (cp embed_cache.bin /out/ 2>/dev/null || true) && rm -rf /out/tools/__pycache__

# ---- run
FROM python:3.12-slim
WORKDIR /app
COPY --from=build /out ./
EXPOSE 7860
# --public: matching only. Nobody can add or remove jobs, upload in bulk or leave a resume on the server.
# --live: the list comes from the repo's workflow, which reads SimplifyJobs and vanshb03 and fetches every
# description on GitHub's machines every 6 hours. The server only downloads the finished list (LIVE_SOURCE=ready).
# LIVE_SOURCE=lists makes the server read the lists itself instead. That needs more than 512 MB of memory with
# ~1,600 jobs: on Render's 512 MB plan it ran out of memory (15 December 2026), so it is not the default.
# --state: the jobs, the embeddings and the fetched descriptions are kept in STATE_DIR. Point it at a disk
# that outlives the container (on Render: a disk mounted at /var/data) and a restart is loaded in seconds.
# Without a disk the folder is inside the container and a restart starts from the cache built above.
# The server runs as root so it can write to a disk the host mounts.
# Some hosts (Render) say which port to listen on in PORT. A Hugging Face Space uses 7860.
ENV STATE_DIR=/var/data LIVE_SOURCE=ready LIVE_EVERY=6h
CMD ["sh", "-c", "exec ./engine --serve --host 0.0.0.0 --port ${PORT:-7860} --public --live --live-source ${LIVE_SOURCE} --live-every ${LIVE_EVERY} --state ${STATE_DIR}"]
