FROM python:3.11-slim@sha256:d53230baf257e695b3d3096b8bfe47bb24ebde171eb74b9d3c5164cf017849cf
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --only-binary=:all: -r requirements.txt
COPY iris.onnx .
RUN echo "2fd989c146a9ae157f3c7844378c9c0250ba395a0e50890bf6d6b26638a7136e  iris.onnx" | sha256sum -c -
COPY app.py MODEL-LICENSE ./
USER 10001:10001
EXPOSE 8080
HEALTHCHECK --start-period=60s --interval=20s --timeout=15s CMD ["bash", "-c", "exec 3<>/dev/tcp/127.0.0.1/8080 && printf 'GET /v2/health/ready HTTP/1.0\\r\\n\\r\\n' >&3 && read -r status <&3 && [[ \"$status\" == HTTP/*\" 200 \"* ]]"]
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","8080","--no-access-log"]
