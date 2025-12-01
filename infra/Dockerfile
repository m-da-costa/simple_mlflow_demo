FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y     curl     git     && rm -rf /var/lib/apt/lists/*

COPY src/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ .

CMD ["tail", "-f", "/dev/null"]
