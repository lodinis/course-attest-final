FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NLTK_DATA=/usr/local/share/nltk_data

COPY requirements.txt .
RUN pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu && \
    grep -vE '^(torch|jupyter|ipykernel|nbconvert)==' requirements.txt > /tmp/req-app.txt && \
    pip install -r /tmp/req-app.txt && \
    rm /tmp/req-app.txt && \
    python -c "import nltk; nltk.download('stopwords', download_dir='/usr/local/share/nltk_data', quiet=True)"

COPY src/ ./src/
COPY app/ ./app/
COPY data/tickets_real.csv ./data/tickets_real.csv
COPY models/ ./models/

EXPOSE 8501

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
