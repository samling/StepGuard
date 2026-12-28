FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY stepguard ./stepguard

RUN pip install --no-cache-dir . && mkdir -p /var/lib/stepguard

EXPOSE 4010 4011

ENTRYPOINT ["stepguard"]
CMD ["--config", "/app/config.yaml"]
