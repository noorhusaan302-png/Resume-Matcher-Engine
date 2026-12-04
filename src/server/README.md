# server

The HTTP side. Raw sockets, no web framework.

- `server.*` is the HTTP server and every route (see the API table in the main README). It also serves `demo.html`.
- `bulk.*` handles bulk uploads: a journal on disk, retries, the failed list, and picking up after a restart.
- `work_queue.h` is the waiting line the bulk workers take work from.
- `llm.*` is the optional language-model step (talks to Ollama).
- `http_client.*` sends one HTTP request over a raw socket (used for Qdrant and Ollama).
- `json.*` is a small JSON reader and writer.

`tests/test_server.py` checks every route against a running server.
