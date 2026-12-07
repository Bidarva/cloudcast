FROM public.ecr.aws/docker/library/python:3.12-slim
# Lambda Web Adapter: lets this normal FastAPI image run on AWS Lambda (does nothing elsewhere)
COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:1.0.1 /lambda-adapter /opt/extensions/lambda-adapter
ENV AWS_LWA_PORT=8000 \
    AWS_LWA_READINESS_CHECK_PATH=/health \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2
WORKDIR /app
COPY api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY cloudcast/ cloudcast/
COPY api/ api/
COPY models/lstm.keras models/meta.joblib models/
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
