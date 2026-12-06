# The hosted Echo server. The browser runs acoustic detection, so the image
# carries FastAPI and the Gemini client only (no torch).

FROM node:22-slim AS web
WORKDIR /src/web
COPY web/package.json web/package-lock.json ./
# onnxruntime-node is only for the tests; its install script downloads binaries.
RUN npm ci --no-audit --no-fund --ignore-scripts
COPY web/ ./
COPY console/ /src/console/
RUN npm run build

FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt && useradd --create-home --uid 10001 echo
COPY backend/ backend/
COPY console/ console/
COPY --from=web /src/web/dist web/dist
USER echo
ENV ECHO_ENV=production PORT=8080
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/healthz').status == 200 else 1)"
CMD ["uvicorn", "backend.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080", \
     "--proxy-headers", "--forwarded-allow-ips", "*", "--ws-max-size", "300000", "--no-server-header", "--no-access-log"]
