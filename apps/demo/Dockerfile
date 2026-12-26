# The public page only (public.py). Build context: apps/demo.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HOME=/tmp
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY public.py curated_examples.py ./

# Never run as root.
RUN useradd --no-create-home --uid 10001 app
USER app

EXPOSE 8501
CMD ["streamlit", "run", "public.py", "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false", \
     "--client.showErrorDetails=none", "--client.toolbarMode=viewer"]
