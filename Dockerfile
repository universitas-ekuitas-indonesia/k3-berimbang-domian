# Optional deployment template; Docker build itself was not executed in this audit.
# The analysis was executed and validated in a Linux Python 3.13.5 virtualenv.
FROM python:3.13.5-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /research
COPY requirements-reference.txt .
RUN pip install --no-cache-dir -r requirements-reference.txt
COPY src ./src
COPY data ./data
COPY protocol ./protocol
COPY tests ./tests
COPY run_reproduction.py predict_profiles.py ./
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
CMD ["python", "run_reproduction.py", "--stage", "all", "--output", "/research/output"]
