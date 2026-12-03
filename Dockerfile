FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv==0.11.17
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-default-groups --no-install-project
ENV PATH="/app/.venv/bin:$PATH"
COPY .streamlit ./.streamlit
COPY src ./src
COPY app ./app
COPY models/final_model.joblib models/evaluation.json models/tuning_summary.json models/importance.json models/by_authority.csv models/valid_scores.csv models/test_scores.csv ./models/
COPY data/raw ./data/raw
EXPOSE 8501
CMD ["streamlit", "run", "app/Home.py", "--server.port=8501", "--server.address=0.0.0.0"]
