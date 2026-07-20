FROM python:3.11-slim

LABEL maintainer="basketball-analysis"
LABEL description="Basketball video analysis pipeline — player tracking, possession detection, match statistics"

WORKDIR /app

# System dependencies for OpenCV and video I/O
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source
COPY . .

# Create runtime directories
RUN mkdir -p data/input data/output stubs reports/heatmaps models logs

# Default: print help if no video is supplied
ENTRYPOINT ["python", "main.py"]
CMD ["--help"]