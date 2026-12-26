FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --only-binary=:all: -r requirements.txt
COPY tabpilot/ tabpilot/
COPY tests/ tests/
COPY results/ results/
CMD ["python","-m","tabpilot.train","--replay","results","--out","replay"]
