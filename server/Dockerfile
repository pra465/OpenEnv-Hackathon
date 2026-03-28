FROM python:3.11-slim

WORKDIR /app

# Copy requirements first (better caching)
COPY server/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all code
COPY . .

# HuggingFace Spaces uses port 7860
EXPOSE 7860

# Start the server
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860"]