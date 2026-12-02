FROM python:3.12-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy UI application, data, and serialized models
COPY . .

# Hugging Face Spaces uses port 7860 by default; Render/Railway inject PORT
ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "gunicorn app:server --bind 0.0.0.0:${PORT} --workers 2 --timeout 120"]
