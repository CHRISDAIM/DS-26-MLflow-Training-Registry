FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir "fastapi>=0.115,<1" "uvicorn>=0.34,<1" "pandas>=2.2,<3" "scikit-learn==1.8.0" "joblib>=1.4,<2"
COPY service.py /app/service.py
ENV MODEL_PATH=/artifacts/occupancy.joblib
USER 10001
EXPOSE 8000
CMD ["uvicorn","service:app","--host","0.0.0.0","--port","8000"]
