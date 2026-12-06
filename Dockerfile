# Use a lightweight Python base image
FROM python:3.11-slim-bookworm

# Set the working directory
WORKDIR /app

# Install system dependencies required by OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY python/requirements.txt ./requirements.txt

RUN pip install --no-cache-dir -r requirements.txt

# Copy the Python implementation
COPY python/ ./python/

# Install the pixelfixer package
RUN pip install --no-cache-dir --no-deps ./python

# Set the command-line entry point
ENTRYPOINT ["pixelfixer"]

# Display usage instructions by default
CMD ["--help"]
