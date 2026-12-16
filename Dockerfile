FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY arabic_rag_eval ./arabic_rag_eval

EXPOSE 8000

CMD ["uvicorn", "arabic_rag_eval.api:app", "--host", "0.0.0.0", "--port", "8000"]
