#!/usr/bin/env bash
# Build the React UI once (dist is served by FastAPI), then start the API. Run from the project root.
set -e
if [ ! -d webui/dist ] || [ -n "$(find webui/src webui/index.html -newer webui/dist/index.html 2>/dev/null | head -1)" ]; then
  (cd webui && npm install && npm run build)
fi
[ -d webui/dist ] || (cd webui && npm install && npm run build)

exec python3 -m uvicorn server.main:app --host 0.0.0.0 --port "${PORT:-8000}"
