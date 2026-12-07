# LogPulse: pipeline + Streamlit dashboard in one image.
#
#   docker build -t logpulse .
#   docker run --rm -p 8501:8501 -v "$PWD/input:/app/input" -v "$PWD/output:/app/output" logpulse
#
# Any .log/.txt/.csv dropped in /app/input is analysed at start-up (results in /app/output),
# and the dashboard's Upload / Paste Logs drawer analyses new files while it runs.
# LLM keys are optional: pass GEMINI_API_KEY or GROQ_API_KEY with -e or --env-file.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    LOGPULSE_INPUT_DIR=/app/input \
    LOGPULSE_OUTPUT_DIR=/app/output

WORKDIR /app

COPY requirements.txt requirements-dev.txt ./
COPY docker/constraints.txt docker/constraints.txt
RUN pip install -r requirements.txt -c docker/constraints.txt

COPY . .

# Strip Windows line endings from the entrypoint in case the repo was checked out on Windows.
RUN useradd --create-home --uid 1000 logpulse \
    && mkdir -p /app/input /app/output /app/data/processed \
    && sed -i 's/\r$//' /app/docker/entrypoint.sh \
    && chmod +x /app/docker/entrypoint.sh \
    && chown -R logpulse:logpulse /app

USER logpulse
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4).status == 200 else 1)"

ENTRYPOINT ["/app/docker/entrypoint.sh"]
CMD ["serve"]
