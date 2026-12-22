#!/bin/bash
set -e

echo "Starting Ollama..."
ollama serve > /tmp/ollama.log 2>&1 &

echo "Waiting for Ollama..."
for i in $(seq 1 60); do
    if curl -fsS http://127.0.0.1:11434/api/tags > /dev/null; then
        break
    fi
    sleep 2
done

if ! curl -fsS http://127.0.0.1:11434/api/tags > /dev/null; then
    echo "Ollama failed to start."
    cat /tmp/ollama.log
    exit 1
fi

echo "Downloading Ollama model..."
ollama pull llama3.2:1b

echo "Checking ChromaDB..."
CHUNK_COUNT=$(python -c 'from src.retrieval.chroma_store import ChromaStore; print(ChromaStore().collection.count())')

if [ "$CHUNK_COUNT" -eq 0 ]; then
    echo "Indexing documents..."
    python -m src.ingestion.ingest --directory documents
else
    echo "Existing document index found: $CHUNK_COUNT chunks"
fi

echo "Starting ResearchIQ..."
exec streamlit run app/streamlit_app.py \
    --server.address 0.0.0.0 \
    --server.port 7860 \
    --server.headless true
