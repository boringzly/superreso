FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime@sha256:7b324d212a4450795b49edba9949b7cdc72429148a64e974334bfe5774d51385

LABEL org.opencontainers.image.title="Dongying x4 super-resolution" \
      org.opencontainers.image.source="https://github.com/boringzly/superreso"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/opt/dongying_vendor
WORKDIR /opt/dongying_x4
COPY requirements-container.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: \
    --target /opt/dongying_vendor -r requirements-container.txt \
    && python -c 'import rasterio, torch; assert torch.version.cuda == "12.8"; print(rasterio.__version__)'
COPY data.py frair.py model.py train.py degrid.py edge_metrics.py compare_detail.py predict.py train_2gpu.sh fetch_pretrained.py ./
COPY third_party ./third_party
RUN python fetch_pretrained.py
CMD ["python", "train.py", "check", "--data-root", "/data"]
