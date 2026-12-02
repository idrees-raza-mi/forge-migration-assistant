FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=7860 DATA_DIR=/home/user/data

# Hugging Face Spaces runs containers as uid 1000
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
USER user

# Build the index into the image: docs are fetched at build time (not stored in the repo) and vectors
# come from the committed cache, so no API key is needed here and cold starts are instant.
# If Atlassian changed a section since the cache was built, the app re-embeds it on first start instead.
RUN python -m app.ingest || echo "index will be built at startup"

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
