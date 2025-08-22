FROM python:3.11-slim

WORKDIR /app

# Install only required system packages
RUN apt-get update && apt-get install -y \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Install torch + torchvision (CPU only) first to lock versions
RUN pip install --no-cache-dir torch==2.0.1+cpu torchvision==0.15.2+cpu \
    --index-url https://download.pytorch.org/whl/cpu

# Downgrade numpy to <2.0 to avoid compatibility issues
RUN pip install --no-cache-dir "numpy<2.0"

# Copy requirements and install rest of dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app/ .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
