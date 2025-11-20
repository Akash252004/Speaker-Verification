FROM python:3.10-slim

ENV DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# System deps for soundfile/librosa/ffmpeg based resampling
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        libsndfile1 \
        ffmpeg && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
COPY api/requirements.txt /app/api_requirements.txt

RUN python -m pip install --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt && \
    pip install --no-cache-dir -r /app/api_requirements.txt

COPY . /app

EXPOSE 8000
EXPOSE 8501

ENV SERVICE=api

CMD ["/bin/bash", "-c", "if [ \"$SERVICE\" = \"streamlit\" ]; then streamlit run api/streamlit_app.py --server.port=8501 --server.address=0.0.0.0; else uvicorn api.main:app --host 0.0.0.0 --port 8000; fi"]


