# syntax=docker/dockerfile:1
# 빌드(루트에서): docker build -f docker/Dockerfile -t model-api:v1.0 .

ARG PYTHON_VERSION=3.12

# ---------- 1단계: 의존성 설치와 가중치 다운로드 ----------
FROM python:${PYTHON_VERSION}-slim AS builder

# 이미지에 넣을 가중치를 정한다. 빌드 때 --build-arg MODEL_NAME=resnet50 으로 바꾼다.
ARG MODEL_NAME=mobilenet_v2

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TORCH_HOME=/opt/torch \
    MODEL_NAME=${MODEL_NAME} \
    PATH="/opt/venv/bin:$PATH"

RUN python -m venv /opt/venv

WORKDIR /build

# 의존성 파일을 소스보다 먼저 복사한다. 소스만 바뀌면 이 레이어는 캐시를 쓴다.
COPY requirements.txt .
RUN pip install -r requirements.txt

# 앱이 쓰는 것과 같은 레지스트리로 가중치를 받아서 항상 런타임과 일치시킨다.
COPY src ./src
RUN python -c "import os; from src.model_loader import MODEL_REGISTRY; factory, weights = MODEL_REGISTRY[os.environ['MODEL_NAME']]; factory(weights=weights)"

# ---------- 2단계: 실행 이미지 ----------
FROM python:${PYTHON_VERSION}-slim AS runtime

ARG MODEL_NAME=mobilenet_v2

# .pyc를 쓰지 않는다 (읽기 전용 파일시스템에서 실행하기 위함).
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    TORCH_HOME=/opt/torch \
    MODEL_NAME=${MODEL_NAME} \
    HOST=0.0.0.0 \
    PORT=8000

# 비루트 사용자
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/torch /opt/torch
COPY src ./src

USER app

EXPOSE 8000

# curl은 slim에 없다. 설치하면 패키지와 취약점이 늘어서 파이썬 한 줄로 대신한다.
# /health가 200이 아니면 urlopen이 예외를 던져 종료 코드가 1이 된다.
HEALTHCHECK --interval=30s --timeout=3s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]

# exec 형식이라 uvicorn이 PID 1로 SIGTERM을 직접 받는다. 워커는 1개다.
# 종료 유예 8초 + 모델 로딩 대기(최대 5초는 로딩 중일 때만)로 스펙의 10초 안에 끝낸다.
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-graceful-shutdown", "8"]
