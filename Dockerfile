FROM python:3.13-slim


WORKDIR /src

# system deps (torch needs this)
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# install uv
RUN pip install --no-cache-dir uv

# copy deps
COPY pyproject.toml uv.lock ./

# install deps
RUN uv pip install --system --no-cache-dir -r pyproject.toml

# copy app
COPY src ./src

COPY best_model.pth .
COPY data/cars_test/cars_test/00964.jpg 00964.jpg

EXPOSE 8000

ENV PYTHONPATH="/src/src"

CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
