# ─────────────────────────────────────────────────────────────────────────────
# Dockerfile — IBM HR Attrition Risk Predictor (Streamlit)
# ─────────────────────────────────────────────────────────────────────────────
# Build:   docker build -t ibm-hr-attrition .
# Run:     docker run -p 8504:8504 ibm-hr-attrition
# ─────────────────────────────────────────────────────────────────────────────

# ── Stage 1: dependency builder ───────────────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /install

# Install only what pip needs to build wheels
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-app.txt .
RUN pip install --upgrade pip \
    && pip install --prefix=/runtime --no-cache-dir -r requirements-app.txt


# ── Stage 2: lean runtime image ───────────────────────────────────────────────
FROM python:3.12-slim AS runtime

# Non-root user for security
RUN useradd --create-home --shell /bin/bash appuser

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /runtime /usr/local

# Copy application source and pre-trained pipeline artifacts
# (Re-run `python -m src.train` locally to regenerate .joblib and metrics.json)
COPY app.py                          ./app.py
COPY final_attrition_pipeline.joblib ./final_attrition_pipeline.joblib
COPY artifacts/                      ./artifacts/
COPY src/                            ./src/
COPY .streamlit/                     ./.streamlit/

# Streamlit runtime settings (non-interactive)
ENV STREAMLIT_SERVER_PORT=8504 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ENABLE_CORS=false \
    STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION=false \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Switch to non-root user
USER appuser

EXPOSE 8504

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8504/_stcore/health')" \
    || exit 1

CMD ["python", "-m", "streamlit", "run", "app.py", \
     "--server.port=8504", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]

