FROM python:3.12.8-slim

WORKDIR /app

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .[test]

COPY tests ./tests
COPY README.md SUBMISSION.md ./

# One-command end-to-end run on sample evaluation data.
CMD ["python", "-m", "src"]
