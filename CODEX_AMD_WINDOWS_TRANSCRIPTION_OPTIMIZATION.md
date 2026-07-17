# Ai Note - AMD Windows 전사 성능 최적화

**Codex 구현 지시서 / Implementation Brief**

- 대상 저장소: [maker-KK/whisper-recorder](https://github.com/maker-KK/whisper-recorder)
- 검토 기준 커밋: `1c445196517fcced9562e9f4aa5d2fe99b58e38b`
- 대상 환경: AMD Ryzen 계열 CPU가 탑재된 Windows x64 노트북
- GPU 전제: Radeon iGPU 또는 dGPU가 있을 수 있으나 정확한 모델은 미확정
- 작성 기준일: 2026-07-10
- 문서 목적: Codex가 저장소를 직접 수정하고 검증할 수 있도록 요구사항, 구조, 구현 순서, 완료 조건을 명확히 지정

> **핵심 결정:** AMD Windows 노트북에서는 GPU 종류를 추측해 특정 가속기를 강제하지 않는다. `whisper.cpp Vulkan`, `whisper.cpp CPU-native`를 동일 음성으로 실측하고 가장 빠른 유효 구성을 자동 선택한다. ROCm/HIP은 공식 지원 하드웨어가 확인된 경우에만 선택 기능으로 허용한다.

<!-- PAGEBREAK -->

## 0. Codex에 대한 최상위 수행 지시

이 문서는 권고사항이 아니라 **구현 명세**입니다. Codex는 현재 저장소를 먼저 읽고, 아래 필수 범위를 구현한 뒤 테스트 및 벤치마크 도구를 남겨야 합니다.

### 0.1 필수 범위

1. 현재 전사 경로의 단계별 시간을 측정하고 RTF(Real-Time Factor)를 기록할 것.
2. 기본 FFmpeg 경로에서 `afftdn`과 `loudnorm`을 제거하고, 음질 보정은 명시적 선택으로 분리할 것.
3. `large-v3` 고정 모델을 `large-v3-turbo-q5_0` 기본 모델로 변경할 수 있는 프로필 구조를 도입할 것.
4. `whisper.cpp` CPU-native 빌드와 Vulkan 빌드를 모두 지원할 것.
5. 실제 사용자 음성 벤치마크 결과를 캐시하고 `auto` 모드에서 최적 백엔드·스레드 수·Flash Attention 사용 여부를 선택할 것.
6. 모델을 요청마다 다시 로드하지 않도록 `whisper-server.exe` 상주 방식을 도입하되, 서버 장애 시 기존 CLI 방식으로 자동 폴백할 것.
7. 전사 동시 실행 수를 기본 1개로 제한할 것.
8. 기존 `/api/process`, SSE 진행상태, Codex 요약, Notion 기록, Google Calendar 연동을 깨뜨리지 않을 것.
9. Windows 경로와 프로세스 실행을 안전하게 처리하고 `shell=True`를 사용하지 않을 것.
10. 단위 테스트, 설정 예제, PowerShell 설치·빌드·벤치마크 스크립트를 추가할 것.

### 0.2 선택 범위

- `faster-whisper` CPU INT8 백엔드는 **필수 범위가 완료된 뒤 별도 커밋**으로 추가할 수 있습니다. 실제 AMD CPU에서 `whisper.cpp`보다 빠르고 품질 기준을 통과한 경우에만 `auto` 후보에 포함합니다.
- 녹음 중 스트리밍 전사는 후속 단계입니다. 이번 필수 구현과 섞지 않습니다.
- ROCm/HIP은 하드웨어가 AMD 공식 Windows 지원 목록에 있고, 설치 상태가 검증된 경우에만 실험 옵션으로 추가합니다.

### 0.3 금지 사항

- GPU가 AMD라는 이유만으로 ROCm/HIP을 기본값으로 선택하지 말 것.
- Windows Defender Application Guard, Smart App Control 등 보안 기능을 자동으로 끄지 말 것.
- 관리자 권한이나 전역 Power Plan 변경을 필수 조건으로 만들지 말 것.
- 벤치마크를 실행하지 않고 속도 향상 수치를 만들어내지 말 것.
- 외부 클라우드 STT로 회의 음성을 전송하지 말 것.
- 사용자 요청마다 모델을 다시 다운로드하지 말 것.
- 여러 전사 프로세스를 무제한 병렬 실행하지 말 것.

## 1. 경영진 요약

현재 구조의 가장 큰 병목은 다음 네 가지입니다.

| 병목 | 현재 상태 | 개선 방향 |
|---|---|---|
| 모델 연산량 | `ggml-large-v3.bin` 고정 | `large-v3-turbo-q5_0`을 기본값으로 사용 |
| 모델 로딩 | 작업마다 `whisper-cli` 새 프로세스 | `whisper-server` 상주 및 CLI 폴백 |
| 오디오 전처리 | 모든 입력에 `highpass + afftdn + loudnorm` | 기본은 단순 리샘플링, 보정은 선택 적용 |
| 하드웨어 활용 | 스레드 8 고정, 백엔드 고정 | CPU/Vulkan/스레드/Flash Attention 실측 자동 선택 |

### 권장 우선순위

1. **전처리 경량화 + Turbo Q5 모델 + greedy 계열 디코딩**
2. **Windows CPU-native 및 Vulkan 빌드 자동 선택**
3. **모델 상주 서버와 장애 폴백**
4. **벤치마크 캐시와 UI 상태 표시**
5. **선택적으로 faster-whisper CPU INT8 비교**
6. **후속으로 녹음 중 부분 전사**

## 2. 현재 저장소 진단

검토 기준 커밋에서 확인한 구조는 다음과 같습니다.

### 2.1 `services/whisper.py`

- `WHISPER_CLI`, `WHISPER_MODEL`, `WHISPER_THREADS`가 전역 환경변수로 고정되어 있습니다.
- 기본 모델은 `ggml-large-v3.bin`, 기본 스레드는 8개입니다.
- 모든 파일을 임시 16kHz mono PCM WAV로 변환합니다.
- 기본 FFmpeg 체인에 `highpass`, `afftdn`, `loudnorm`이 항상 적용됩니다.
- 매 요청마다 새로운 `whisper-cli` 프로세스를 시작합니다.
- Silero VAD와 `--max-context 0`은 이미 적용되어 있습니다.
- 결과 JSON을 디스크에 생성하고 로그 폴더에 복사합니다.

### 2.2 `services/pipeline.py`

- 전사는 `run_in_executor`에서 한 번에 수행됩니다.
- 전체 전사 시간은 기록하지만, 전처리·모델 로딩·추론 시간이 분리되지 않습니다.
- 오디오 길이는 마지막 세그먼트의 종료 시각에 의존합니다.
- `chars_per_sec < 1.5` 품질 경고는 있으나 백엔드 선택에는 사용되지 않습니다.

### 2.3 `main.py`

- `/api/process`는 요청마다 `asyncio.create_task()`를 생성합니다.
- 전사 동시 실행 제한이 없어 여러 작업이 CPU·GPU·메모리를 경쟁할 수 있습니다.
- FastAPI lifespan은 존재하므로 상주 Whisper 서버의 시작·종료를 관리하기 적합합니다.

### 2.4 프런트엔드

- 시스템 오디오, 마이크, 믹스 입력을 이미 구분합니다.
- 녹음은 WebM/Opus를 우선 사용합니다.
- 입력 소스 정보가 `/api/process`로 전달되지 않아 서버가 전처리 정책을 달리할 수 없습니다.
- 사용자가 속도·품질 프로필이나 백엔드 상태를 볼 수 없습니다.

### 2.5 패키지 구성

`pyproject.toml`에는 FastAPI, httpx, pycaw 등이 있으나 하드웨어 진단용 `psutil`과 선택 백엔드인 `faster-whisper`는 없습니다. `httpx`가 이미 있으므로 로컬 `whisper-server` 호출에 재사용합니다.

## 3. AMD Windows 환경에서의 기술 선택

### 3.1 기본 1순위: whisper.cpp Vulkan

`whisper.cpp`는 Vulkan을 cross-vendor GPU 가속 경로로 공식 지원합니다. Radeon iGPU와 dGPU 모두 Vulkan 드라이버가 제공될 가능성이 높으므로 가장 먼저 시험할 GPU 경로입니다. 다만 저전력 iGPU는 메모리 공유와 전력 제한 때문에 CPU보다 느릴 수 있으므로 반드시 실측해야 합니다. [R2]

### 3.2 안전한 폴백: whisper.cpp CPU-native

CPU 빌드는 현재 노트북에서 직접 `GGML_NATIVE=ON`으로 컴파일합니다. 이렇게 하면 해당 Ryzen CPU가 제공하는 AVX/AVX2/FMA 및, 지원되는 경우 AVX-512 명령 집합을 빌드 시점에 활용할 수 있습니다. `GGML_NATIVE`는 현재 시스템 최적화를 위한 공식 CMake 옵션입니다. [R2]

### 3.3 선택 실험: OpenBLAS CPU 빌드

`whisper.cpp`는 OpenBLAS를 통한 encoder 가속을 공식 지원합니다. CPU-only 환경에서 유효할 수 있으나, 모든 Ryzen 노트북에서 항상 빠르다고 가정할 수 없습니다. 기본 CPU-native 빌드와 별도 후보로 벤치마크할 때만 사용합니다. [R2]

### 3.4 ROCm/HIP을 기본값으로 사용하지 않는 이유

AMD의 최신 Windows HIP SDK는 지원 GPU/APU 목록이 제한되어 있습니다. 일반적인 구형 Radeon 또는 모든 Ryzen APU가 자동으로 지원되는 것이 아닙니다. 또한 Windows의 Ryzen용 ROCm은 현재 전체 스택이 아니라 제한된 PyTorch 중심 지원이며, 공식 문서에도 제약이 명시되어 있습니다. 정확한 GPU/APU 모델이 지원 목록에 없으면 HIP 빌드를 시도하지 않습니다. [R5] [R6] [R7]

### 3.5 선택 후보: faster-whisper CPU INT8

`faster-whisper`는 CTranslate2와 CPU INT8을 지원하고, 공식 Intel CPU 벤치마크에서는 일부 구성에서 whisper.cpp보다 빠른 결과가 보고되어 있습니다. 그러나 해당 수치는 AMD Ryzen에 대한 보장이 아니므로, 선택 의존성으로 추가하고 동일 음성에서 실측한 경우에만 자동 선택 후보가 됩니다. [R4]

### 3.6 이번 단계에서 제외할 기술

- OpenVINO: 공식 whisper.cpp 문서상 Intel CPU/GPU 중심 경로이므로 AMD 노트북 기본 경로에서 제외합니다.
- DirectML 기반 별도 Whisper 구현: 현재 저장소 구조를 크게 변경하고 유지보수 표면을 넓히므로 제외합니다.
- Ryzen AI NPU/XDNA: 정확한 NPU 모델이 미확정이고 현재 whisper.cpp 기본 백엔드가 아니므로 제외합니다.

## 4. 목표 아키텍처

```text
Browser
  ├─ audio_profile: system | mic | mix | upload
  ├─ transcription_profile: fast | balanced | quality
  └─ enhance_audio: true | false
          │
          ▼
FastAPI /api/process
          │
          ▼
MeetingPipeline
          │
          ▼
AutoTranscriber
  ├─ WhisperCppServerTranscriber
  │    ├─ Vulkan server
  │    └─ CPU-native server
  ├─ WhisperCppCliTranscriber       # 장애 폴백
  └─ FasterWhisperCpuTranscriber    # 선택 기능
          │
          ▼
TranscriptionMetrics + BenchmarkCache
          │
          ▼
기존 Codex 요약 → Notion → Calendar
```

### 설계 원칙

- 상위 파이프라인은 구체적인 Whisper 구현을 알지 못합니다.
- 전사 결과 스키마는 기존 `{text, segments, duration}`과 호환됩니다.
- 백엔드 장애 시 동일 요청을 CPU CLI로 한 번만 재시도합니다.
- 벤치마크 캐시가 없을 때는 장시간 자동 벤치마크를 시작하지 않습니다. 먼저 안전한 CPU 또는 성공한 Vulkan smoke test를 사용하고, 사용자가 별도 벤치마크를 실행하면 최적값을 저장합니다.
- 하드웨어 또는 모델 파일이 바뀌면 캐시를 무효화합니다.

## 5. 필수 구현 상세

### 5.1 전사 인터페이스 분리

다음 구조를 추가합니다.

```text
services/
  transcription/
    __init__.py
    types.py
    profiles.py
    auto.py
    whisper_cpp_cli.py
    whisper_cpp_server.py
    server_manager.py
    benchmark.py
    hardware.py
    faster_whisper_cpu.py       # 선택 범위
```

권장 타입은 다음과 같습니다.

```python
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

@dataclass(frozen=True)
class TranscriptionRequest:
    audio_path: Path
    language: str = "ko"
    initial_prompt: str = ""
    audio_profile: str = "upload"
    transcription_profile: str = "balanced"
    enhance_audio: bool = False

@dataclass
class TranscriptionMetrics:
    backend: str
    model: str
    threads: int
    audio_duration_sec: float
    preprocess_sec: float
    inference_sec: float
    total_sec: float
    rtf: float
    cold_start: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

@dataclass
class TranscriptionResult:
    text: str
    segments: list[dict[str, Any]]
    duration: float
    metrics: TranscriptionMetrics

class Transcriber(Protocol):
    def transcribe(self, request: TranscriptionRequest) -> TranscriptionResult:
        ...
```

`services/whisper.py`는 당분간 호환 facade로 남기고 내부적으로 `AutoTranscriber`를 호출하게 합니다. 한 번에 삭제하여 대규모 회귀를 만들지 않습니다.

### 5.2 프로필 정의

| 프로필 | 기본 모델 | 디코딩 | 용도 |
|---|---|---|---|
| `fast` | `large-v3-turbo-q5_0` | beam 1, best-of 1, no-fallback | 빠른 초안 |
| `balanced` | `large-v3-turbo-q5_0` | beam 1, best-of 1, fallback 유지 | 기본값 |
| `quality` | `large-v3-turbo` 또는 기존 `large-v3` | 기본 beam/fallback | 중요 고객 회의 |

필수 규칙:

- 한국어이므로 `.en` 모델을 사용하지 않습니다.
- 기본 프로필은 `balanced`입니다.
- `--max-context 0`과 용어집 prompt는 유지합니다.
- `--flash-attn`은 `auto | on | off`로 만들고 실제 백엔드별 벤치마크 결과로 결정합니다.
- `--no-timestamps`는 현재 파이프라인이 타임스탬프를 사용하지 않는다는 사실을 확인한 뒤 실험 플래그로만 추가합니다. JSON 스키마 회귀 테스트 없이 기본 활성화하지 않습니다.

### 5.3 오디오 전처리 경량화

기본 FFmpeg 명령은 다음 정도로 단순화합니다.

```python
cmd = [
    ffmpeg_exe,
    "-y",
    "-hide_banner",
    "-loglevel", "error",
    "-i", str(src),
    "-map", "0:a:0",
    "-vn",
    "-ac", "1",
    "-ar", "16000",
    "-c:a", "pcm_s16le",
    str(dst),
]
```

음질 보정을 사용자가 선택한 경우에만 다음과 같이 적용합니다.

```python
if request.enhance_audio:
    cmd[cmd.index("-ac"):cmd.index("-ac")] = [
        "-af", "highpass=f=200,afftdn=nf=-25"
    ]
```

필수 조건:

- 기본 경로에서는 `loudnorm`을 제거합니다.
- `system` 입력은 기본적으로 보정하지 않습니다.
- `mic`, `mix`, `upload`도 기본은 보정하지 않되 UI에서 선택할 수 있습니다.
- 이미 16kHz mono PCM16 WAV이면 FFmpeg 변환을 건너뜁니다.
- 원본 오디오 길이는 `ffprobe`로 구합니다.
- 임시 파일은 `%LOCALAPPDATA%\AiNote\temp`와 같은 로컬 SSD 경로를 사용하고 항상 정리합니다.
- 원시 Whisper JSON 보관은 `WHISPER_SAVE_RAW_JSON=0`을 기본으로 변경합니다.

### 5.4 입력 소스 전달

프런트엔드 submit 코드에 다음 값을 추가합니다.

```javascript
const audioProfile = activeTab === "record"
  ? (document.querySelector('input[name="recSource"]:checked')?.value || "mic")
  : "upload";

fd.append("audio_profile", audioProfile);
fd.append("transcription_profile", $("transcriptionProfile").value);
fd.append("enhance_audio", $("enhanceAudio").checked ? "1" : "0");
```

`main.py`의 `/api/process`는 위 필드를 선택 Form 인자로 받고, 누락 시 기존 요청과 호환되는 기본값을 사용합니다.

### 5.5 모델 상주 서버

`whisper-server.exe`를 FastAPI lifespan에서 관리합니다.

필수 동작:

1. 선택된 백엔드의 서버 실행 파일과 모델 경로를 검증합니다.
2. `127.0.0.1`에만 바인딩합니다.
3. `subprocess.Popen`에 리스트 인자를 전달하고 `shell=False`를 사용합니다.
4. Windows에서는 `CREATE_NO_WINDOW`를 사용해 불필요한 콘솔 창을 막습니다.
5. 지정 포트가 준비될 때까지 제한 시간 내에 확인합니다.
6. 서버 로그를 회전 로그 파일로 남깁니다.
7. 추론 실패 시 서버를 한 번 재시작하고, 다시 실패하면 CPU CLI로 폴백합니다.
8. 애플리케이션 종료 시 자식 프로세스를 정상 종료하고, 실패하면 제한 시간 후 강제 종료합니다.
9. `/load` 같은 모델 변경 기능을 외부 네트워크에 노출하지 않습니다.

권장 실행 파라미터 예시는 다음과 같습니다.

```text
whisper-server.exe
  --host 127.0.0.1
  --port 8766
  --model <large-v3-turbo-q5_0.bin>
  --language ko
  --threads <autotuned>
  --processors 1
  --max-context 0
  --beam-size 1
  --best-of 1
  --vad
  --vad-model <silero-vad.bin>
```

Fast 프로필은 요청별 파라미터 또는 별도 서버 설정에서 `no-fallback`을 적용합니다. 서버가 요청별로 지원하지 않는 옵션은 서버 시작 구성과 프로필을 맞추고, 필요 시 프로필 변경 시 서버를 재시작합니다.

### 5.6 동시성 제한

전사 자원은 기본 한 개만 허용합니다.

```python
self._transcription_semaphore = asyncio.Semaphore(
    int(os.environ.get("TRANSCRIPTION_MAX_CONCURRENCY", "1"))
)
```

`MeetingPipeline._transcribe()`에서 세마포어를 획득한 뒤 실행합니다. 요약과 Notion 기록은 기존 방식으로 유지합니다.

## 6. Windows 하드웨어 감지와 자동 선택

### 6.1 수집할 정보

- Windows 버전과 아키텍처
- CPU 이름
- 물리 코어와 논리 코어 수
- 전체 메모리
- GPU 이름, 드라이버 버전, 전용 메모리 표시값
- 배터리/AC 연결 상태
- CPU/Vulkan/선택적 HIP 실행 파일 존재 여부
- whisper.cpp 버전 또는 커밋
- 모델 파일 크기와 SHA-256

`psutil`을 필수 의존성으로 추가하고, CPU/GPU 상세 이름은 PowerShell `Get-CimInstance`를 사용합니다. `wmic`은 사용하지 않습니다.

```powershell
Get-CimInstance Win32_Processor |
  Select-Object Name, NumberOfCores, NumberOfLogicalProcessors

Get-CimInstance Win32_VideoController |
  Select-Object Name, DriverVersion, AdapterRAM
```

### 6.2 하드웨어 fingerprint

아래 요소를 정규화해 SHA-256 fingerprint를 만듭니다.

```text
OS version
CPU name + physical/logical cores
GPU names + driver versions
total RAM
whisper.cpp build commit
model SHA-256
backend build type
```

fingerprint가 바뀌면 기존 benchmark cache를 사용하지 않습니다.

### 6.3 Vulkan 검증

- `VULKAN_SDK` 존재 여부는 **빌드 가능성**을 의미합니다.
- 실제 실행 가능성은 Vulkan 빌드의 `whisper-cli` 또는 `whisper-server` smoke test로 확인합니다.
- `vulkaninfo`가 있으면 진단에 사용하되 필수 런타임 의존성으로 만들지 않습니다.
- Vulkan 실행 성공만으로 최종 선택하지 않습니다. 실제 회의 샘플 RTF를 CPU와 비교합니다.

### 6.4 CPU 스레드 자동 튜닝

기본 `8` 고정을 제거하고 `auto`를 지원합니다.

```python
physical = psutil.cpu_count(logical=False) or 1
logical = psutil.cpu_count(logical=True) or physical

candidates = sorted({
    max(1, physical // 2),
    max(1, physical - 1),
    physical,
    min(logical, physical + 2),
})
```

벤치마크 규칙:

- `processors=1`을 기본으로 하여 과도한 중첩 병렬화를 피합니다.
- 각 후보를 1회 warm-up 후 2회 측정합니다.
- 중앙값 RTF를 사용합니다.
- CPU 온도·전력 제한으로 긴 작업에서 성능이 달라질 수 있으므로 30초 미만 샘플만 사용하지 않습니다. 2~5분 대표 음성을 권장합니다.
- AC 연결 시의 결과와 배터리 상태를 함께 기록합니다.
- 전력 설정을 자동 변경하지 않습니다.

## 7. 자동 벤치마크 설계

### 7.1 후보 구성

필수 후보:

1. `whisper_cpp_cpu_native` + Turbo Q5 + balanced
2. `whisper_cpp_vulkan` + Turbo Q5 + balanced
3. 위 두 후보 각각 Flash Attention on/off
4. CPU 후보의 스레드 수 조합

선택 후보:

5. `whisper_cpp_cpu_openblas`
6. `faster_whisper_cpu_int8`

### 7.2 측정값

```json
{
  "backend": "whisper_cpp_vulkan",
  "profile": "balanced",
  "model": "large-v3-turbo-q5_0",
  "threads": 8,
  "flash_attn": true,
  "audio_duration_sec": 301.4,
  "preprocess_sec": 2.1,
  "cold_start_sec": 4.8,
  "inference_sec": 36.2,
  "total_sec": 38.3,
  "rtf": 0.120,
  "transcript_chars": 4210,
  "quality": {
    "similarity_to_baseline": 0.93,
    "glossary_recall": 0.96,
    "duplicate_ratio": 0.01,
    "sparse": false
  }
}
```

위 숫자는 형식 예시이며 실제 결과가 아닙니다.

### 7.3 품질 게이트

현재 `large-v3` 결과를 한 번 기준 transcript로 생성하고 후보 결과와 비교합니다.

- 결과가 비어 있지 않을 것
- 기준 대비 정규화 문자 유사도가 기본 `0.88` 이상일 것
- 용어집 단어 recall이 기준보다 5%p 이상 낮지 않을 것
- 비정상 반복 비율이 설정 기준 이하일 것
- 기존 sparse transcript 경고를 발생시키지 않을 것
- 알려진 환각 문자열 패턴이 증가하지 않을 것

임계값은 환경변수로 조정 가능하게 합니다. 가장 빠르더라도 품질 게이트를 통과하지 못한 후보는 자동 선택하지 않습니다.

### 7.4 선택 정책

```text
valid_candidates = candidates passing correctness and quality gates
selected = lowest median warm RTF among valid_candidates
fallback = cpu-native balanced
```

cold-start와 warm inference를 모두 표시하되, 모델 상주 운영의 선택 기준은 warm RTF입니다.

### 7.5 벤치마크 인터페이스

다음 중 하나를 구현합니다.

```text
POST /api/transcription/benchmark
  multipart: file, glossary(optional)
  response: job_id

GET /api/status/{job_id}
  기존 SSE 재사용
```

또는 CLI를 제공합니다.

```powershell
python -m scripts.benchmark_transcription `
  --file "C:\meetings\benchmark.m4a" `
  --language ko `
  --runs 2
```

결과는 다음 위치에 저장합니다.

```text
logs/transcription_benchmarks/<timestamp>.json
logs/transcription_benchmarks/<timestamp>.md
logs/transcription_backend_cache.json
```

회의 원본 파일은 복사하거나 보존하지 않습니다.

## 8. Windows 빌드 및 설치 스크립트

### 8.1 파일 구성

```text
scripts/windows/
  build_whisper.ps1
  download_models.ps1
  diagnose_hardware.ps1
  benchmark_transcription.ps1
```

### 8.2 CPU-native 빌드

```powershell
param(
  [string]$WhisperRoot = "$env:LOCALAPPDATA\AiNote\whisper.cpp"
)

cmake -S $WhisperRoot `
  -B "$WhisperRoot\build-cpu" `
  -G "Visual Studio 17 2022" `
  -A x64 `
  -DGGML_NATIVE=ON `
  -DGGML_LTO=ON `
  -DGGML_VULKAN=OFF `
  -DGGML_HIP=OFF

cmake --build "$WhisperRoot\build-cpu" `
  --config Release `
  --parallel
```

필수 검증:

- `whisper-cli.exe -h` 성공
- `whisper-server.exe -h` 성공
- 짧은 WAV smoke test 성공
- 실행 로그에서 AVX/AVX2/FMA 상태 기록

### 8.3 Vulkan 빌드

```powershell
if (-not $env:VULKAN_SDK) {
  Write-Warning "Vulkan SDK가 없어 Vulkan 빌드를 건너뜁니다. CPU 빌드는 계속 사용 가능합니다."
  exit 0
}

cmake -S $WhisperRoot `
  -B "$WhisperRoot\build-vulkan" `
  -G "Visual Studio 17 2022" `
  -A x64 `
  -DGGML_NATIVE=ON `
  -DGGML_LTO=ON `
  -DGGML_VULKAN=ON `
  -DGGML_HIP=OFF

cmake --build "$WhisperRoot\build-vulkan" `
  --config Release `
  --parallel
```

Vulkan SDK가 없거나 빌드에 실패해도 전체 설치를 실패 처리하지 않습니다. CPU 경로를 남깁니다.

### 8.4 버전 고정

- 기본 설치는 whisper.cpp의 검증된 stable tag를 고정합니다.
- 빌드한 commit/tag를 앱 상태와 benchmark fingerprint에 기록합니다.
- upstream 업데이트는 자동으로 따라가지 말고 별도 명시적 업데이트 절차를 둡니다.

## 9. 환경변수 명세

`.env.example`을 Windows 중심으로 정리하되 기존 변수는 가능한 한 호환합니다.

```dotenv
# Backend selection
TRANSCRIBER_BACKEND=auto
# auto|whisper_cpp_vulkan|whisper_cpp_cpu|whisper_cpp_cli|faster_whisper_cpu
TRANSCRIPTION_PROFILE=balanced
# fast|balanced|quality
TRANSCRIPTION_MAX_CONCURRENCY=1

# whisper.cpp executables
WHISPER_CPP_CPU_CLI=C:\Users\<USER>\AppData\Local\AiNote\whisper.cpp\build-cpu\bin\Release\whisper-cli.exe
WHISPER_CPP_CPU_SERVER=C:\Users\<USER>\AppData\Local\AiNote\whisper.cpp\build-cpu\bin\Release\whisper-server.exe
WHISPER_CPP_VULKAN_CLI=C:\Users\<USER>\AppData\Local\AiNote\whisper.cpp\build-vulkan\bin\Release\whisper-cli.exe
WHISPER_CPP_VULKAN_SERVER=C:\Users\<USER>\AppData\Local\AiNote\whisper.cpp\build-vulkan\bin\Release\whisper-server.exe

# Models
WHISPER_MODEL_BALANCED=C:\Users\<USER>\AppData\Local\AiNote\models\ggml-large-v3-turbo-q5_0.bin
WHISPER_MODEL_QUALITY=C:\Users\<USER>\AppData\Local\AiNote\models\ggml-large-v3.bin
WHISPER_VAD_MODEL=C:\Users\<USER>\AppData\Local\AiNote\models\ggml-silero-v6.2.0.bin

# Runtime tuning
WHISPER_THREADS=auto
WHISPER_PROCESSORS=1
WHISPER_FLASH_ATTN=auto
WHISPER_SERVER_HOST=127.0.0.1
WHISPER_SERVER_PORT=8766
WHISPER_SERVER_START_TIMEOUT=30

# Audio
FFMPEG_EXE=ffmpeg
FFPROBE_EXE=ffprobe
AUDIO_ENHANCE_DEFAULT=0
WHISPER_SAVE_RAW_JSON=0
TRANSCRIPTION_TEMP_DIR=C:\Users\<USER>\AppData\Local\AiNote\temp

# Benchmark
TRANSCRIPTION_BENCHMARK_CACHE=logs\transcription_backend_cache.json
TRANSCRIPTION_MIN_SIMILARITY=0.88
```

설정 로딩은 `AppConfig`로 이동하고, 모듈 import 시점의 전역 Path 생성은 최소화합니다. 테스트에서 환경변수 오염 없이 설정 객체를 주입할 수 있어야 합니다.

## 10. API 및 UI 변경

### 10.1 상태 API

```text
GET /api/transcription/status
```

권장 응답:

```json
{
  "backend": "whisper_cpp_vulkan",
  "profile": "balanced",
  "model": "large-v3-turbo-q5_0",
  "threads": 8,
  "flash_attn": true,
  "server_running": true,
  "hardware": {
    "cpu": "AMD Ryzen ...",
    "gpu": ["AMD Radeon ..."],
    "physical_cores": 8,
    "logical_cores": 16
  },
  "benchmark": {
    "cached": true,
    "selected_rtf": 0.12,
    "measured_at": "2026-07-10T00:00:00Z"
  },
  "last_job": {
    "rtf": 0.14,
    "preprocess_sec": 2.0,
    "inference_sec": 42.1
  }
}
```

### 10.2 프런트엔드

- `전사 모드`: 빠름 / 균형 / 품질
- `음질 보정`: 기본 OFF, 예상 지연 설명 표시
- 상태 badge: `Vulkan · Turbo Q5 · 8 threads`
- 최근 처리 결과: `60분 오디오 → 7분 12초, RTF 0.12`
- 설정 영역에 `성능 벤치마크` 버튼 추가
- 벤치마크가 없으면 `자동 선택 미측정`으로 명시

### 10.3 기존 호환성

새 Form 필드는 모두 선택값이며, 기존 클라이언트가 보내지 않으면 다음 기본값을 사용합니다.

```text
audio_profile=upload
transcription_profile=balanced
enhance_audio=false
```

## 11. 파일별 변경 요구사항

| 파일 | 필수 변경 |
|---|---|
| `services/whisper.py` | 호환 facade, 전역 고정값 축소, 새 transcriber 호출 |
| `services/pipeline.py` | 세마포어, 새 request 필드, metrics 로깅 및 결과 포함 |
| `services/app_config.py` | Windows 실행 파일·모델·temp·benchmark 설정 추가 |
| `main.py` | lifespan 서버 관리, status/benchmark API, 새 Form 필드 |
| `static/index.html` | 프로필·음질보정·백엔드 상태·벤치마크 UI |
| `pyproject.toml` | `psutil` 추가, faster-whisper는 optional dependency |
| `.env.example` | Windows 중심 경로 및 신규 설정 설명 |
| `README.md` | Windows 설치·빌드·벤치마크·폴백 설명 |
| `scripts/windows/*` | 진단, CPU/Vulkan 빌드, 모델 준비, 벤치마크 |
| `tests/*` | 설정, 전처리, 선택 로직, 서버 폴백, metrics 테스트 |

## 12. 테스트 요구사항

### 12.1 단위 테스트

- 기본 전처리 명령에 `loudnorm`과 `afftdn`이 없는지 확인
- `enhance_audio=True`에서만 보정 필터가 포함되는지 확인
- 16kHz mono PCM16 WAV 변환 skip 판단 테스트
- `WHISPER_THREADS=auto` 후보 생성 테스트
- benchmark cache fingerprint 일치/불일치 테스트
- Vulkan 실패 시 CPU 선택 테스트
- 서버 요청 실패 시 CLI 폴백 테스트
- 동시성 1 제한 테스트
- Windows 경로와 공백 포함 실행 파일 처리 테스트
- 기존 `{text, segments, duration}` 호환 테스트
- RTF 계산에서 `ffprobe` 원본 길이를 사용하는지 확인

### 12.2 통합 테스트

실제 Whisper 실행이 필요한 테스트는 환경 플래그로 분리합니다.

```powershell
$env:RUN_WHISPER_INTEGRATION_TESTS="1"
python -m unittest discover -s tests -v
```

통합 테스트는 다음을 검증합니다.

- CPU CLI smoke test
- CPU server warm request 2회
- Vulkan smoke test가 가능한 환경에서만 Vulkan 실행
- 서버 강제 종료 후 재시작 또는 CLI 폴백
- 한국어 30초 샘플의 비어 있지 않은 결과

### 12.3 회귀 방지

- Codex 로그인, 요약, Notion, Calendar 관련 기존 테스트를 모두 유지합니다.
- 외부 서비스가 없어도 전사 계층 단위 테스트가 실행되도록 mock을 사용합니다.
- 벤치마크 결과 숫자를 테스트 fixture로 하드코딩해 실제 하드웨어 성능을 판정하지 않습니다.

## 13. 완료 조건

필수 구현은 다음 조건을 모두 만족해야 완료입니다.

### 기능

- 기존 업로드 및 녹음 처리 흐름이 동작합니다.
- `auto` 백엔드가 캐시된 benchmark 결과를 사용합니다.
- Vulkan이 없거나 실패해도 CPU로 정상 처리합니다.
- 상주 서버가 실패해도 요청이 CPU CLI로 한 번 폴백됩니다.
- 전사 결과에 backend, model, threads, preprocessing time, inference time, RTF가 포함됩니다.

### 성능

- 동일 대표 음성에서 기존 `large-v3 + 전체 필터 + 매번 CLI` 기준을 측정합니다.
- balanced warm RTF가 기준 대비 최소 25% 개선되는 구성을 찾는 것을 목표로 합니다.
- 25%를 달성하지 못하면 실패를 숨기지 않고 모든 후보 결과와 선택 사유를 보고합니다.
- 기본 전처리 시간은 기존 전체 필터보다 감소해야 합니다.
- 여러 작업을 동시에 실행했을 때 무제한 프로세스가 생성되지 않아야 합니다.

### 품질

- 자동 선택 구성은 설정된 문자 유사도 및 용어집 recall 기준을 통과해야 합니다.
- 반복·환각·빈 결과가 증가한 후보는 속도가 빨라도 선택하지 않습니다.
- `quality` 프로필은 기존 `large-v3` 수준을 유지할 수 있어야 합니다.

### 운영

- Windows 재시작 후에도 문서화된 명령으로 실행할 수 있습니다.
- 서버는 localhost에만 열립니다.
- 모델과 로그 위치가 명확합니다.
- 원본 회의 음성이 benchmark 폴더에 복사되지 않습니다.
- README와 `.env.example`만 보고 재설치할 수 있습니다.

## 14. 선택 구현: faster-whisper CPU INT8

필수 범위 완료 후 다음 조건으로만 구현합니다.

```python
from faster_whisper import WhisperModel

model = WhisperModel(
    "turbo",
    device="cpu",
    compute_type="int8",
    cpu_threads=selected_threads,
    num_workers=1,
)
```

권장 조건:

- 모델 객체를 프로세스 내 singleton으로 유지합니다.
- `condition_on_previous_text=False`를 사용해 현재 `--max-context 0` 정책과 유사하게 맞춥니다.
- Silero VAD를 활성화합니다.
- 기존 전처리 WAV를 재사용하거나 PyAV 직접 디코딩을 비교합니다.
- `pyproject.toml`의 optional dependency로 유지합니다.
- 설치되지 않은 경우 앱이 실패하지 않고 후보에서 제외합니다.
- AMD CPU의 실제 RTF와 품질 게이트를 통과하지 못하면 기본값으로 선택하지 않습니다.

## 15. 후속 단계: 녹음 중 전사

이번 필수 PR 이후 별도 프로젝트로 진행합니다.

- AudioWorklet으로 PCM을 추출합니다.
- 15~30초 단위 버퍼와 1~2초 overlap을 사용합니다.
- WebSocket으로 서버에 전송합니다.
- 회의 중 부분 전사를 수행하고 기존 SSE UI에 반영합니다.
- 회의 종료 시 남은 구간만 처리하고 중복 문장을 병합합니다.

이 단계는 총 연산량을 크게 줄이지 않더라도 회의 종료 후 체감 대기시간을 줄입니다. 현재 MediaRecorder의 1초 WebM chunk를 독립 파일처럼 바로 전사하는 방식은 컨테이너 헤더 문제를 일으킬 수 있으므로 사용하지 않습니다.

## 16. Codex에 그대로 전달할 실행 프롬프트

```text
Repository: maker-KK/whisper-recorder
Baseline commit reviewed by the brief: 1c445196517fcced9562e9f4aa5d2fe99b58e38b
Target: AMD Ryzen Windows x64 laptop. Exact Radeon model is unknown.

Read CODEX_AMD_WINDOWS_TRANSCRIPTION_OPTIMIZATION.md completely and implement the mandatory scope only.

Rules:
1. Inspect the current repository and run the existing test suite before editing.
2. Preserve /api/process, SSE progress, Codex summarization, Notion, and Google Calendar behavior.
3. Implement lightweight audio preprocessing, Turbo Q5 profiles, a Transcriber abstraction, CPU/Vulkan whisper.cpp backends, persistent whisper-server management, CPU CLI fallback, concurrency limiting, hardware diagnostics, benchmark caching, metrics, UI status, PowerShell scripts, and tests.
4. Do not make ROCm/HIP the default. Do not disable Windows security features. Do not require admin rights.
5. Do not claim performance gains without running a benchmark. Add tools that produce JSON and Markdown benchmark reports.
6. Keep faster-whisper CPU INT8 and recording-time streaming out of the mandatory implementation. They may be described as follow-up work only.
7. Use localhost-only binding for whisper-server and never use shell=True.
8. Make all new API form fields optional and backward compatible.
9. Implement robust failure handling: Vulkan -> CPU server/CLI fallback, and server -> CLI fallback.
10. Add or update README.md, .env.example, pyproject.toml, scripts/windows, and tests.

Work in coherent commits. At the end, provide:
- changed file list,
- architecture summary,
- tests executed and results,
- benchmark command to run on the actual laptop,
- any unverified hardware-dependent assumptions,
- rollback instructions.

Do not fabricate benchmark numbers or state that the optimization is complete if integration tests were not run on the AMD laptop.
```

## 17. Codex 최종 보고 형식

Codex의 최종 응답은 다음 순서를 따릅니다.

1. **구현 요약**
2. **변경 파일 목록**
3. **기존 호환성 설명**
4. **테스트 결과**
5. **실제 노트북에서 실행할 PowerShell 명령**
6. **벤치마크 결과 또는 미실행 사유**
7. **선택된 백엔드와 선택 근거**
8. **알려진 위험 및 후속 과제**
9. **롤백 방법**

## 18. 참고 자료

- **[R1] Ai Note 저장소 기준 커밋** - [maker-KK/whisper-recorder @ 1c445196](https://github.com/maker-KK/whisper-recorder/tree/1c445196517fcced9562e9f4aa5d2fe99b58e38b)
- **[R2] whisper.cpp 공식 README** - [Windows, Vulkan, AMD ROCm, OpenBLAS, quantization](https://github.com/ggml-org/whisper.cpp/blob/master/README.md)
- **[R3] whisper.cpp 모델 목록** - [large-v3-turbo 및 quantized 모델](https://github.com/ggml-org/whisper.cpp/blob/master/models/README.md)
- **[R4] faster-whisper 공식 README** - [CPU INT8 및 공식 benchmark](https://github.com/SYSTRAN/faster-whisper/blob/master/README.md)
- **[R5] AMD HIP SDK Windows 시스템 요구사항** - [Windows 지원 GPU/APU 목록](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/reference/system-requirements.html)
- **[R6] AMD Ryzen Windows ROCm 지원 매트릭스** - [지원 Ryzen AI APU 목록](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityryz/windows/windows_compatibility.html)
- **[R7] AMD Ryzen Windows ROCm 제한사항** - [Windows에서의 현재 제약](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/limitations/limitationsryz.html)
- **[R8] whisper.cpp CLI 옵션** - [threads, processors, beam, best-of, no-fallback, flash-attn](https://github.com/ggml-org/whisper.cpp/blob/master/examples/cli/README.md)

---

**문서 종료**
