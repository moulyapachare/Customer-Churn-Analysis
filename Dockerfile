# Container that serves the Streamlit demo.
# Build:  docker build -t telco-churn .
# Run:    docker run -p 8501:8501 telco-churn
FROM python:3.11-slim

WORKDIR /app

# Install deps first so Docker can cache this layer.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the project.
COPY . .

# Train at build time so the image ships with a ready model.
# (Requires data/raw/Telco-Customer-Churn.csv to be present in the build context.)
RUN python -m src.train || echo "No dataset at build time; train at runtime instead."

EXPOSE 8501

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
