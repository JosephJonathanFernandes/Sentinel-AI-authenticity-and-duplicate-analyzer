# syntax=docker/dockerfile:1
FROM python:3.12-slim

# The app imports itself as the ``sentinel`` package, so keep the repository
# in a directory named ``sentinel`` under /workspace with that parent on the
# import path.
WORKDIR /workspace/sentinel

# System dependencies for OpenCV / Pillow / reportlab
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

ENV PYTHONPATH=/workspace

# Expose Streamlit port
EXPOSE 8501

# Run the Streamlit dashboard via the supported run.py flags
CMD ["python", "run.py", "--host", "0.0.0.0", "--port", "8501"]
