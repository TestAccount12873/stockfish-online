FROM python:3.12-slim

# Install the Stockfish package available in Debian's repositories.
# The exact engine version depends on the Debian package repository.
RUN apt-get update && \
    apt-get install -y --no-install-recommends stockfish && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .

ENV STOCKFISH_PATH=/usr/games/stockfish

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-10000}"]
