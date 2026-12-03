#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Load local secrets (QDRANT_API_KEY) if present.
if [ -f env.sh ]; then
  # shellcheck disable=SC1091
  source env.sh
fi

# Start the Qdrant vector store used by localRAG.
# The BGE-M3 embedding service is a separate repo; start it with:
#   cd ../bge-m3-flagemb-fastapi-server
#   docker compose -f docker-compose.bge-m3.yml up -d

docker compose -p qdrant -f docker-compose.qdrant.yml up -d
