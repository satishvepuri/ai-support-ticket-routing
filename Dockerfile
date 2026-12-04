FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app/ app/
COPY data/ data/
RUN useradd -m -u 10001 appuser && mkdir -p artifacts reports && chown -R appuser:appuser /app
USER appuser
RUN python -m app.train
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
