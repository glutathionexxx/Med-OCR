FROM python:3.11-slim

WORKDIR /app

# System deps for OpenCV and EasyOCR
RUN apt-get update && apt-get install -y \
    libglib2.0-0 libsm6 libxext6 libxrender-dev libgomp1 \
    libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy service code
COPY main.py ocr.py ./

# Pre-download EasyOCR English model at build time
# so the container starts instantly without waiting for a download
RUN python -c "import easyocr; easyocr.Reader(['en'], verbose=False)"

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
