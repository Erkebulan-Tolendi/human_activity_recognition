# Build from the folder that make_package.py creates:  docker build -t human-ai .
FROM python:3.14-slim
RUN useradd --create-home --uid 1000 app
WORKDIR /home/app/site
COPY requirements.txt ./
COPY webapp/requirements.txt webapp/
# The extra index provides PyTorch without the large NVIDIA libraries.
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt -r webapp/requirements.txt
COPY --chown=app . .
USER app
# HAR_ACCESS_CODE should be set as a secret; without it a random code is printed in the log.
ENV HAR_DEVICE=cpu HAR_HOST=0.0.0.0 HAR_PROXY_IPS=* HAR_MAX_UPLOAD_MB=100 HAR_MAX_LIVE=1 PORT=7860
EXPOSE 7860
CMD ["python", "webapp/launch.py", "--public", "--no-browser"]
