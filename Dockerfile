FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY corpus ./corpus
RUN useradd --create-home app && chown app /app
USER app
EXPOSE 8000
# Ollama runs outside the container. Point OLLAMA_URL at it.
ENV OLLAMA_URL=http://host.docker.internal:11434
CMD ["uvicorn", "--factory", "rag_lab.api:create_app", "--host", "0.0.0.0", "--port", "8000"]
