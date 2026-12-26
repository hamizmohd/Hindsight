FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
# ssh-keygen signs verdicts.
RUN apt-get update && apt-get install -y --no-install-recommends openssh-client \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir ".[postgres]" && useradd --create-home app && mkdir /data && chown app /data
USER app
ENV HINDSIGHT_DB=/data/hindsight.db
VOLUME /data
EXPOSE 8321
HEALTHCHECK CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8321/healthz', timeout=3)"]
# Refuses to start unless HINDSIGHT_TOKEN is set, because it listens on the network.
CMD ["hindsight", "serve", "--host", "0.0.0.0"]
