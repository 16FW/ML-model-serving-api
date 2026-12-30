# API 레퍼런스

기준 버전: 1.0.0 (`GET /info`의 `api.version`). 아래 예시는 실제 서버의 출력이며, 재현이 어려운 응답은 "테스트로 검증"이라고 표시했다.

## 1. 공통 규칙

- Base URL 예시는 `http://localhost:8000`이다.
- 필드 이름은 snake_case, 시각은 ISO 8601 UTC(`2026-12-30T07:09:31.358Z`)다.
- 모든 응답은 JSON이다. 개발 환경에서는 들여쓰기가 있고 운영 환경에서는 한 줄(compact)이다.
- 모든 에러는 같은 형식이다 (6절).
- 모든 응답에 `X-Correlation-ID`, `X-Response-Time`, 보안 헤더가 붙는다 (7절).

| 엔드포인트 | 메서드 | 설명 |
|---|---|---|
| `/predict` | POST | 이미지 한 장을 분류한다 (multipart) |
| `/health` | GET | 서비스와 모델 상태 |
| `/info` | GET | 모델, API, 제한값 정보 |

## 2. POST /predict

이미지 한 장을 올리면 확률이 높은 순서대로 클래스를 돌려준다.

### 요청

`multipart/form-data`이며 필드는 둘이다.

| 필드 | 필수 | 설명 |
|---|---|---|
| `file` | 예 | 이미지 파일 (최대 10MB, 이미지 크기 제한은 8절) |
| `top_k` | 아니오 | 돌려줄 클래스 수. **폼 필드**다 (쿼리 문자열 아님). 기본 5, 범위 1~10 |

```bash
curl -F "file=@cat.jpg" -F "top_k=3" http://localhost:8000/predict
```

### 성공 응답 (200)

```
HTTP/1.1 200 OK
cache-control: no-cache
content-type: application/json
x-correlation-id: e3d4bba0-aedb-423c-86eb-f830b69fe06f
x-response-time: 37
x-content-type-options: nosniff
x-frame-options: DENY
x-xss-protection: 1; mode=block
```

```json
{
  "success": true,
  "predictions": [
    {"rank": 1, "class_name": "theater curtain", "confidence": 0.0119},
    {"rank": 2, "class_name": "red wine", "confidence": 0.005},
    {"rank": 3, "class_name": "wall clock", "confidence": 0.0049}
  ],
  "latency_ms": 32,
  "timestamp": "2026-12-30T07:09:31.358Z"
}
```

| 필드 | 설명 |
|---|---|
| `predictions[].rank` | 1부터 시작하는 순위 (확률 내림차순) |
| `predictions[].class_name` | 클래스 이름 |
| `predictions[].confidence` | 확률. 소수 4자리로 반올림한다 |
| `latency_ms` | 서버가 요청을 처리한 시간(정수, ms). 핸들러 시작부터 응답을 만들 때까지이며 슬롯 대기 시간을 포함한다. 본문 수신과 파싱 시간은 빠진다 |

`latency_ms`와 `X-Response-Time`은 **재는 구간이 다르다** (7절).

### top_k 규칙

| 보낸 값 | 결과 |
|---|---|
| 생략 | 기본값 5 |
| 빈 값 (`top_k=`) | 기본값 5. 폼 파서가 "보내지 않음"으로 읽는다 |
| 1~10의 정수 | 그 값 |
| `abc`, `1.5`, `0`, `11`, `-1`, 공백(`" "`) | 400 `INVALID_PARAMETER` |

공백은 빈 값과 **다르게** 400이다. 다만 `curl -F "top_k= "`는 공백을 지우고 빈 값으로 보내므로 공백을 보내려면 `--form-string`을 쓴다.

```bash
curl --form-string "top_k= " -F "file=@cat.jpg" http://localhost:8000/predict
```

```json
{
  "success": false,
  "error": {
    "code": "INVALID_PARAMETER",
    "message": "top_k must be an integer.",
    "correlation_id": "8ed8b0a1-8338-4828-b52c-a8cf995c9462",
    "timestamp": "2026-12-30T07:09:31.424Z",
    "details": {"parameter": "top_k", "reason": "not an integer", "actual": " "}
  }
}
```

범위를 벗어나면 `details`에 허용 범위가 들어간다.

```json
"details": {"parameter": "top_k", "min": 1, "max": 10, "actual": 11}
```

### 검증 순서

앞 단계에서 걸리면 뒤는 보지 않는다. 같은 요청은 늘 같은 에러를 받는다.

| 순서 | 검사 | 실패 시 |
|---|---|---|
| 1 | Content-Type이 `multipart/form-data`인가 | 415 `UNSUPPORTED_MEDIA_TYPE` |
| 2 | `file` 필드가 있는가 | 400 `MISSING_FILE` |
| 3 | `top_k`가 1~10의 정수인가 | 400 `INVALID_PARAMETER` |
| 4 | 파일이 비어 있지 않고 한도 이하인가 | 400 `EMPTY_FILE` / 413 `FILE_TOO_LARGE` |
| 5 | 모델이 준비되었는가 | 503 `MODEL_NOT_READY` |
| 6 | 슬롯을 얻었는가 | 503 `SERVER_BUSY` |
| 7 | 이미지를 읽고 추론이 마감 안에 끝났는가 | 400 `INVALID_IMAGE_FORMAT` / 400 `IMAGE_DIMENSIONS_TOO_LARGE` / 504 `TIMEOUT` / 503 `OUT_OF_MEMORY` |

입력 실수(2~4)가 모델 상태(5)보다 앞이라서, 모델이 로딩 중이어도 잘못된 요청은 항상 같은 400을 받는다.

## 3. GET /health

```bash
curl -i http://localhost:8000/health
```

정상 (200):

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_name": "mobilenet_v2",
  "uptime_seconds": 0.4,
  "timestamp": "2026-12-30T07:09:31.313Z"
}
```

모델이 로딩 중이거나 로딩에 실패하면 503이며 `Retry-After: 60`이 붙는다:

```json
{
  "status": "unhealthy",
  "model_loaded": false,
  "reason": "Model is loading",
  "timestamp": "2026-12-30T07:00:12.723Z"
}
```

`/health`의 본문은 6절의 에러 형식이 아니라 위 상태 형식이다.

## 4. GET /info

```bash
curl http://localhost:8000/info
```

```json
{
  "model": {
    "name": "mobilenet_v2",
    "framework": "pytorch",
    "version": "2.16.0+cpu",
    "input_shape": [1, 3, 224, 224],
    "output_classes": 1000
  },
  "api": {
    "version": "1.0.0",
    "endpoints": ["/predict", "/health", "/info"]
  },
  "limits": {
    "max_file_size_mb": 10,
    "max_image_dimension": 4096,
    "timeout_seconds": 30
  }
}
```

`model.version`은 프레임워크(PyTorch) 버전이고 `api.endpoints`는 경로만 담는다.

## 5. 제한값

| 항목 | 값 | 설정 |
|---|---|---|
| 파일 크기 | 10MB | `MAX_FILE_SIZE_MB` |
| 이미지 크기 | `max_image_dimension`(4096) 이하 | `MAX_IMAGE_DIMENSION` |
| 요청 마감 | 30초 | `REQUEST_TIMEOUT_SECONDS` |
| 슬롯 대기 상한 | 5초 (마감을 넘지 않음) | `QUEUE_WAIT_TIMEOUT_SECONDS` |
| `top_k` | 기본 5, 범위 1~10 | `TOP_K_DEFAULT`, `TOP_K_MAX` |
| 요청 본문 상한 | 파일 한도 + 64KB (멀티파트 오버헤드) | 파일 한도에서 계산 |

본문이 상한을 넘으면 서버는 본문을 끝까지 읽지 않고 413을 돌려준다.

## 6. 에러

### 형식

모든 에러(프레임워크가 만든 404, 405, 검증 오류 포함)가 같은 형식이다.

```json
{
  "success": false,
  "error": {
    "code": "MISSING_FILE",
    "message": "The 'file' field is required.",
    "correlation_id": "41e7968a-7c0a-41e5-a91f-2274051b8ece",
    "timestamp": "2026-12-30T07:00:12.774Z",
    "details": {"parameter": "file"}
  }
}
```

`error.correlation_id`는 응답 헤더 `X-Correlation-ID`와 같고 서버 로그의 같은 ID로 요청을 추적할 수 있다. `details`는 코드마다 내용이 다르며 없으면 `{}`다.

### 에러 코드

| 코드 | 상태 | Retry-After | 설명 |
|---|---|---|---|
| `MISSING_FILE` | 400 | 없음 | `file` 필드가 없다 |
| `EMPTY_FILE` | 400 | 없음 | 파일 크기가 0이다 |
| `FILE_TOO_LARGE` | 413 | 없음 | 파일이 한도(10MB)를 넘는다 |
| `UNSUPPORTED_MEDIA_TYPE` | 415 | 없음 | 요청이 `multipart/form-data`가 아니다 |
| `INVALID_IMAGE_FORMAT` | 400 | 없음 | 이미지로 읽을 수 없는 파일이다 |
| `IMAGE_DIMENSIONS_TOO_LARGE` | 400 | 없음 | 이미지 크기가 한도(4096)를 넘는다 |
| `INVALID_PARAMETER` | 400 | 없음 | `top_k` 등 파라미터가 잘못되었거나 요청 본문이 깨졌다 |
| `NOT_FOUND` | 404 | 없음 | 없는 경로 |
| `METHOD_NOT_ALLOWED` | 405 | 없음 | 허용되지 않는 메서드 (`Allow` 헤더 포함) |
| `MODEL_NOT_READY` | 503 | 60초 | 모델이 로딩 중이거나 로딩에 실패했다 |
| `SERVER_BUSY` | 503 | 5초 | 슬롯 대기 시간 안에 처리 순서가 오지 않았다. **스펙 확장** (아래) |
| `TIMEOUT` | 504 | 없음 | 슬롯을 얻은 뒤 마감(30초)을 넘겼다 |
| `MODEL_ERROR` | 500 | 없음 | 추론 중 오류 |
| `OUT_OF_MEMORY` | 503 | 60초 | 메모리가 부족하다 |
| `INTERNAL_ERROR` | 500 | 없음 | 그 밖의 서버 오류. 내부 정보는 응답에 넣지 않는다 |

`Retry-After` 값은 초 단위 숫자이며 `SERVER_BUSY`는 `BUSY_RETRY_AFTER_SECONDS`, 나머지 503은 `RETRY_AFTER_SECONDS`로 바꿀 수 있다.

**스펙 확장**: 요구사항 스펙은 503의 사유로 과부하를 인정하지만 그 이름 붙은 코드는 없어서 `SERVER_BUSY`를 추가했다 (429 `RATE_LIMIT_EXCEEDED`는 선택 사항이라 쓰지 않았다). 슬롯은 보통 몇 초 안에 비므로 60초가 아니라 짧은 `Retry-After`를 쓴다.

### 실제 응답 예

파일이 한도를 넘을 때 (413). 서버가 본문을 끝까지 읽지 않으므로 `details`에는 한도만 있다. 본문을 다 받은 뒤 파일 크기만 넘은 경우(한도와 한도+64KB 사이)에는 `actual_bytes`도 들어간다.

```json
{
  "success": false,
  "error": {
    "code": "FILE_TOO_LARGE",
    "message": "File exceeds the 10 MB limit.",
    "correlation_id": "139c2437-1d6a-4d73-b7c8-5ef9e104834a",
    "timestamp": "2026-12-30T07:00:12.886Z",
    "details": {"max_file_size_mb": 10}
  }
}
```

JSON으로 요청했을 때 (415):

```json
{
  "success": false,
  "error": {
    "code": "UNSUPPORTED_MEDIA_TYPE",
    "message": "Content-Type must be multipart/form-data.",
    "correlation_id": "5eb7990d-d03a-4042-a486-4b859f193c4c",
    "timestamp": "2026-12-30T07:00:12.894Z",
    "details": {"expected": "multipart/form-data", "actual": "application/json"}
  }
}
```

모델 로딩 중 (503, `Retry-After: 60`):

```json
{
  "success": false,
  "error": {
    "code": "MODEL_NOT_READY",
    "message": "The model is not ready.",
    "correlation_id": "14d34b9b-b189-4adb-bfb2-e0a55c956d78",
    "timestamp": "2026-12-30T07:00:12.752Z",
    "details": {"reason": "Model is loading"}
  }
}
```

`GET /predict`처럼 잘못된 메서드 (405, `Allow: POST`):

```json
{
  "success": false,
  "error": {
    "code": "METHOD_NOT_ALLOWED",
    "message": "This method is not allowed for the requested resource.",
    "correlation_id": "7cf74341-9a6c-483b-92e3-16f4d059a6b7",
    "timestamp": "2026-12-30T07:00:12.909Z",
    "details": {}
  }
}
```

아래 세 가지는 느린 가짜 추론을 쓰는 통합 테스트(`tests/test_predict.py`)로 검증한 계약이며 `correlation_id`와 `timestamp` 값은 예시다.

`SERVER_BUSY` (503, `Retry-After: 5`):

```json
{
  "success": false,
  "error": {
    "code": "SERVER_BUSY",
    "message": "The server is busy. Please retry later.",
    "correlation_id": "00000000-0000-4000-8000-000000000000",
    "timestamp": "2026-12-30T07:10:00.000Z",
    "details": {"queue_wait_seconds": 5.0}
  }
}
```

`TIMEOUT` (504):

```json
{
  "success": false,
  "error": {
    "code": "TIMEOUT",
    "message": "The request took too long to process.",
    "correlation_id": "00000000-0000-4000-8000-000000000000",
    "timestamp": "2026-12-30T07:10:30.000Z",
    "details": {"timeout_seconds": 30}
  }
}
```

`OUT_OF_MEMORY` (503, `Retry-After: 60`):

```json
{
  "success": false,
  "error": {
    "code": "OUT_OF_MEMORY",
    "message": "The server ran out of memory. Please retry later.",
    "correlation_id": "00000000-0000-4000-8000-000000000000",
    "timestamp": "2026-12-30T07:10:00.000Z",
    "details": {}
  }
}
```

## 7. 응답 헤더

| 헤더 | 붙는 곳 | 설명 |
|---|---|---|
| `X-Correlation-ID` | 모든 응답 | 요청 추적 ID. 클라이언트가 `X-Request-ID`를 보내면(영문자, 숫자, `.`, `_`, `-`만, 1~64자) 그 값을 쓰고, 없거나 형식이 틀리면 서버가 UUID를 만든다 |
| `X-Response-Time` | 모든 응답 | 요청을 받아 응답을 보낼 때까지의 시간, **숫자만** (단위 ms, 예: `37`) |
| `X-Content-Type-Options` | 모든 응답 | `nosniff` |
| `X-Frame-Options` | 모든 응답 | `DENY` |
| `X-XSS-Protection` | 모든 응답 | `1; mode=block` |
| `Cache-Control` | `/predict` 성공 응답 | `no-cache` |
| `Retry-After` | 503 응답 (`/health` 포함) | 다시 시도할 때까지 기다릴 초 (숫자만) |
| `Allow` | 405 응답 | 허용되는 메서드 |

`X-Response-Time`은 미들웨어에서 요청 전체를 재고, `latency_ms`는 핸들러 안에서만 잰다. 같은 요청에서 `latency_ms=32`, `X-Response-Time=37`처럼 `X-Response-Time`이 약간 더 크다 (멀티파트 파싱과 응답 직렬화 차이).

## 8. 동시 처리와 대기열

추론은 CPU를 많이 쓰므로 동시에 돌 수 있는 수를 `MAX_CONCURRENT_PREDICTIONS`개(기본 1)로 제한한다 (슬롯). 슬롯이 다 찼을 때의 동작은 다음과 같다.

1. 요청은 슬롯이 비기를 **비동기로** 기다린다 (스레드를 쓰지 않는다). 대기 상한은 `min(5초, 남은 마감 시간)`이다.
2. 그 안에 슬롯을 못 얻으면 503 `SERVER_BUSY`(`Retry-After: 5`)다.
3. 슬롯을 얻으면 파일을 읽고 추론한다. 처리 마감은 대기 시간까지 합쳐 **하나의 30초**다 (업로드 수신 시간은 제외).
4. 슬롯을 얻은 뒤 마감을 넘기면 504 `TIMEOUT`이다. 슬롯을 얻은 시점에 이미 마감이 지났다면 작업을 시작하지 않고 슬롯을 돌려준 뒤 같은 504를 낸다.

**504가 나도 슬롯은 작업이 끝날 때까지 돌아오지 않는다.** 스레드는 강제로 멈출 수 없어서, 요청이 끝났다고 슬롯을 돌려주면 이전 작업이 아직 도는 중에 새 작업이 시작되어 동시 실행 수 제한이 깨진다. 그래서 `TIMEOUT` 직후에는 한동안 새 요청이 `SERVER_BUSY`를 받을 수 있고 작업이 끝나면 다시 정상 처리된다 (이 순서를 통합 테스트로 확인했다).

한도는 **프로세스마다** 따로 적용된다. `uvicorn --workers N`으로 띄우면 한도와 모델이 N배가 되므로 컨테이너는 워커 1개로 두고 확장은 컨테이너 수로 한다.

## 9. 요구사항 스펙과 다른 점

| 항목 | 내용 |
|---|---|
| `SERVER_BUSY` | 스펙에 없는 확장 코드 (6절) |
| `latency_ms` | 스펙은 "요청 수신부터 응답 송신까지, 네트워크 제외"이고 구현은 "핸들러 시작부터 응답 생성까지"다. 본문 수신과 파싱 시간이 빠진다 |
| 응답 필드 이름 | 클래스 이름 필드는 `class_name`이다 |
| 실행 파일 | 스펙의 `python src/app.py` 대신 `uvicorn src.main:app`으로 실행한다 |
