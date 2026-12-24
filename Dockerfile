FROM ghcr.io/astral-sh/uv:python3.12-trixie-slim AS build
WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_NO_DEV=1 UV_PYTHON_DOWNLOADS=0
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project
COPY src ./src
RUN uv sync --locked --no-editable

FROM python:3.12-slim-trixie
RUN useradd --uid 1000 --create-home app
WORKDIR /app
COPY --from=build /app/.venv ./.venv
COPY live ./live
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
USER 1000
EXPOSE 7860
CMD ["uvicorn", "--factory", "foodprices.api:from_environment", "--host", "0.0.0.0", "--port", "7860"]
