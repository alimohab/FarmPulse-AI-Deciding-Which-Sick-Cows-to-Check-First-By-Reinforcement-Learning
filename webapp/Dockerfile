FROM python:3.13-slim
WORKDIR /app
RUN pip install --no-cache-dir numpy==2.1.3
COPY New-outputs ./New-outputs
COPY baselines/results ./baselines/results
COPY webapp ./webapp
ENV HOST=0.0.0.0 PORT=8000
EXPOSE 8000
USER nobody
CMD ["python", "-B", "webapp/server.py"]
