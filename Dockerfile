FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV OLLAMA_HOST=127.0.0.1:11434
ENV OLLAMA_MODEL=llama3.2:1b
ENV CHROMA_PERSIST_DIR=data/chroma
ENV EMBEDDING_MODEL=all-MiniLM-L6-v2

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

RUN curl -fsSL https://ollama.com/install.sh | sh

COPY . .

RUN chmod +x start.sh

EXPOSE 7860

CMD ["bash", "-c", "sed -i 's/\r$//' start.sh && sed -i '1s/^\xEF\xBB\xBF//' start.sh && bash start.sh"]
