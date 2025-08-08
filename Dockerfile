FROM python:3.10-slim

# Install required system packages for sentencepiece
RUN apt-get update && apt-get install -y \
    cmake \
    build-essential \
    pkg-config \
 && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all source files
COPY . .

# Set PORT environment variable (used by Cloud Run)
ENV PORT=8080

# Run FastAPI app using uvicorn
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
