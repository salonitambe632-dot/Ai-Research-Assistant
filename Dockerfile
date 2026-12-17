FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV DATA_DIR=/app/data
VOLUME ["/app/data"]
EXPOSE 8501
# UI:   docker run -p 8501:8501 --env-file .env -v $(pwd)/data:/app/data research-assistant
# API:  override CMD with: uvicorn api:app --host 0.0.0.0 --port 8000
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
