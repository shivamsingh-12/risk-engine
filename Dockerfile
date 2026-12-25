# The public demo (Phase 23): qre_run, qre_stream and the web app in one image (the last stage, built by default).
# The risk service (Phase 27) is its own stage: docker build --target service -t qre-serve .
#   docker build -t qre-demo .
#   docker run --rm -p 8000:10000 qre-demo        then open http://localhost:8000
ARG BASE=python:3.13-slim-trixie

# 1. Compile the C++ programs. The compiler and headers stay behind in this stage.
FROM ${BASE} AS build
RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ cmake ninja-build libeigen3-dev \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY cpp cpp
RUN cmake -G Ninja -B build -S cpp -DCMAKE_BUILD_TYPE=Release \
      -DQRE_BUILD_TESTS=OFF -DQRE_BUILD_EXPERIMENTS=OFF \
      -DCMAKE_EXE_LINKER_FLAGS="-static-libstdc++ -static-libgcc -s" \
 && cmake --build build --target qre_run qre_stream qre_serve

# The risk service alone: one static C++ program, no Python.
FROM ${BASE} AS service
COPY --from=build /src/build/apps/qre_serve /usr/local/bin/qre_serve
USER 10001
EXPOSE 8090
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s \
  CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8090/healthz', timeout=4)"]
STOPSIGNAL SIGTERM
CMD ["qre_serve", "--host", "0.0.0.0", "--port", "8090"]

# 2. The server: Python, two libraries, the two programs, the price file.
FROM ${BASE} AS app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 \
    PYTHONPATH=/app/python_reference QRE_RUN=/app/bin/qre_run QRE_STREAM=/app/bin/qre_stream \
    QRE_BAKED=/app/baked PORT=10000
WORKDIR /app
COPY deploy/requirements.txt deploy/requirements.txt
RUN pip install --no-cache-dir -r deploy/requirements.txt
COPY data/market_data/long_history_close.csv data/market_data/
# The track record (Phase 33): the nightly forecasts and their outcomes, and the 20-year replay
COPY data/ledger data/ledger
#Phase 41: the fitted implied-volatility surfaces (tools/fit_surfaces.py)
COPY data/surfaces data/surfaces
#Phase 42: each ticker's daily dollar volume (refreshed with the prices)
COPY data/liquidity.json data/
COPY python_reference/qre python_reference/qre
# The screenshot reader (Phase 30): pinned npm packages, checked against their sha512 hashes; ~15 MB, kept out of git.
COPY tools/fetch_ocr.py tools/
RUN python tools/fetch_ocr.py
COPY --from=build /src/build/apps/qre_run /src/build/apps/qre_stream bin/
# Byte-compile once here (the running user cannot write to /app), and compute the examples' results.
# chmod: a checkout may have owner-only files, and the server runs as another user.
RUN python -m compileall -q python_reference/qre && python -m qre.web.demo bake "$QRE_BAKED" && chmod -R a+rX /app

USER 10001
EXPOSE 10000
HEALTHCHECK --interval=60s --timeout=10s --start-period=30s --start-interval=3s \
  CMD ["python", "-c", "import os, urllib.request as u; u.urlopen(f\"http://127.0.0.1:{os.environ['PORT']}/healthz\", timeout=4)"]
CMD ["python", "-m", "qre.web", "--demo", "--host", "0.0.0.0"]
