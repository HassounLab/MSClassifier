# MSClassifier web app (CPU only). Build from the repository root, with the weights in place
# (app/model.safetensors and third_party/frigid/checkpoints/mist_msg.pt; see app/README.md):
#   build:  docker build -f app/Dockerfile -t msclassifier .
#   run:    docker run --rm -p 7860:7860 msclassifier     then open http://127.0.0.1:7860
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    GRADIO_SERVER_NAME=0.0.0.0 GRADIO_SERVER_PORT=7860 GRADIO_ANALYTICS_ENABLED=False \
    FRIGID_ROOT=/app/third_party/frigid

# small X libraries RDKit's wheel can need on a slim image
RUN apt-get update && apt-get install -y --no-install-recommends libxrender1 libxext6 && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 app
WORKDIR /app

COPY app/requirements-app.txt .
RUN pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements-app.txt

# subformula assignment from src/, FRIGID's MIST code, license and weights, then the app, model and examples
COPY --chown=app:app src/__init__.py src/definitions_canopus.py src/
COPY --chown=app:app src/models/__init__.py src/models/hmcnf.py src/models/
COPY --chown=app:app src/utils/__init__.py src/utils/frigid.py src/utils/mist_encoder.py src/utils/mist_form.py src/utils/
COPY --chown=app:app third_party/frigid third_party/frigid
COPY --chown=app:app app app
USER app
WORKDIR /app/app
EXPOSE 7860
CMD ["python", "app.py"]
