FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app
COPY requirements.txt requirements-ai.txt ./
RUN pip install -r requirements.txt && pip install 'torch>=2.6,<3' --index-url https://download.pytorch.org/whl/cpu && groupadd -g 10001 microscan && useradd -u 10001 -g 10001 -M microscan
COPY backend/ backend/
COPY frontend/ frontend/
COPY scripts/ scripts/
COPY tests/ tests/
RUN mkdir -p models datasets reports research_data && chown 10001:10001 research_data
USER 10001:10001
EXPOSE 8000
CMD ["python", "backend/server.py"]
