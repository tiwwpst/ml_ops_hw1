FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ .

RUN mkdir -p /input /output

VOLUME /input
VOLUME /output

CMD ["python", "main.py"]