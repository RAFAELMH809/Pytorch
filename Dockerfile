FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY . .

EXPOSE 10000

CMD ["sh", "-c", "gunicorn -b 0.0.0.0:${PORT:-10000} app:app"]