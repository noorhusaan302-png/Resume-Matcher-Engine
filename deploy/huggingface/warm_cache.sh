#!/bin/sh
# Fills embed_cache.bin while the image is built: starts the engine, loads the internship list into it
# once, and stops it. The engine writes every embedding to embed_cache.bin as it goes.
set -e
./engine --serve --port 7861 --jobs /tmp/warm_jobs.json --bulk-dir /tmp/warm_bulk > /tmp/warm.log 2>&1 &
ENGINE=$!
trap 'kill $ENGINE 2>/dev/null || true' EXIT
for i in $(seq 1 60); do
    python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7861/health', timeout=2)" 2>/dev/null && break
    sleep 1
done
python3 tools/fetch_jobs.py --ready --push http://127.0.0.1:7861
ls -l embed_cache.bin
