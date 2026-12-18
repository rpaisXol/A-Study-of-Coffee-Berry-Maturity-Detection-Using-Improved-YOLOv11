# A Study of Coffee Berry Maturity Detection Using Improved YOLOv11 with EfficientNetV2 and Instance-Aware Repeat Factor Sampling in Smart Farms

### IJIBC (2025) 논문 PyTorch 구현 코드 — Improved YOLOv11 · EfficientNetV2-S · Dynamic Head · IRFS

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14.0-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![TorchVision](https://img.shields.io/badge/TorchVision-0.29.0-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4.105-042AFF?style=flat-square)
![Paper](https://img.shields.io/badge/Paper-IJIBC%202025-4B8BBE?style=flat-square)
[![DOI](https://img.shields.io/badge/DOI-10.7236%2FIJIBC.2025.17.3.11-00599C?style=flat-square)](https://doi.org/10.7236/IJIBC.2025.17.3.11)

> **스마트팜 사진에서 커피 열매의 위치와 숙도를 동시에 검출**
>
> - **숙도 4단계**　미숙 · 반숙 · 완숙 · 과숙
> - **검출 모델**　EfficientNetV2-S 백본과 Dynamic Head를 결합한 YOLOv11
> - **학습 방식**　숙도별 사진 수와 열매 수를 함께 반영하는 IRFS

**[Conda 환경 설정](#conda)** · **[데이터셋 준비](#dataset)** · **[학습 명령어 모음](TRAINING.md)**

---

## 📄 논문 정보 (Paper Reference)

- **제목**　A Study of Coffee Berry Maturity Detection Using Improved YOLOv11 with EfficientNetV2 and Instance-Aware Repeat Factor Sampling in Smart Farms
- **저자**　Taewook Kim, Heejun Youn, Yuseong Lee, Yongcheon Cho, Jin Sik Min, Seunghyun Lee, Soonchul Kwon
- **소속**　Kwangwoon University, Minong Bio Co.
- **학술지**　*International Journal of Internet, Broadcasting and Communication (IJIBC)*, Vol. 17, No. 3, pp. 11–19, 2025
- **DOI**　[10.7236/IJIBC.2025.17.3.11](https://doi.org/10.7236/IJIBC.2025.17.3.11)

### 논문 방법론 ➔ 코드 구현 매핑

| 논문 핵심 요소 | 구현 파일 | 구현 방식 |
| :--- | :--- | :--- |
| **EfficientNetV2 백본** | [모델 YAML](ultralytics/cfg/models/11/yolo11n-coffee.yaml), [trainer.py](coffee/trainer.py) | ImageNet으로 초기화한 EfficientNetV2-S에서 해상도가 다른 특징 맵 3개 추출 |
| **YOLOv11 특징 결합** | [모델 YAML](ultralytics/cfg/models/11/yolo11n-coffee.yaml) | SPPF, C2PSA, C3k2로 열매의 위치 정보와 주변 맥락 결합 |
| **Dynamic Head** | [head.py · DynamicDetect](ultralytics/nn/modules/head.py#L267), [tasks.py](ultralytics/nn/tasks.py#L2078) | 변형 합성곱으로 특징을 읽을 위치 조정 후 해상도별 가중치와 채널별 활성화 함수 적용 |
| **Instance-Aware Repeat Factor Sampling** | [data.py · IRFSSampler](coffee/data.py) | 숙도별 사진 비율과 박스 비율을 활용한 사진별 반복 횟수 계산 |
| **검증 및 모델 비교** | [trainer.py](coffee/trainer.py), [results.py](coffee/results.py), [progress.py](coffee/progress.py) | 에포크별 손실 및 검출 지표 기록, 검증 mAP50–95 기준 최적 모델 선택 |

---

## 논문 구현 특징 정리

1. **세 해상도에서 열매 검출**
   - 입력 이미지 640×640 → 특징 맵 80×80, 40×40, 20×20
   - 검출 후보 총 8,400개 = 80² + 40² + 20²
   - 중복 박스 제거 전 출력 `[배치, 8, 8400]`의 채널 구성은 좌표 4개와 숙도 점수 4개

2. **[Dynamic Head](https://github.com/microsoft/DynamicHead)로 인접 해상도의 특징 결합**
   - 40×40 특징 맵 기준으로 80×80 특징은 축소, 20×20 특징은 확대 후 결합
   - 위치 보정, 해상도별 가중치, 채널별 동적 활성화를 64채널 블록 하나로 구현

3. **[IRFS](https://arxiv.org/abs/2305.08069)로 사진별 반복 횟수 조절**
   - 과숙 열매 10개가 한 장에 몰린 경우와 열 장에 하나씩 찍힌 경우를 구분
   - 여러 숙도가 섞인 사진에는 가장 드문 숙도의 반복 계수 적용

4. **숙도 구분에 필요한 색상 정보 보존**
   - `gentle` 기본 설정에서 색조 고정, 채도·밝기 변화 최소화
   - `original` 설정에서 Mosaic, MixUp, Copy-Paste와 대비 변화, 노이즈, 부분 가림 적용
   - 검증 시 학습용 증강 제외

---

## 1. 로컬 개발 환경 및 실행 가이드

<a id="conda"></a>

### 1.1. Conda 환경 활성화

- **실행 위치**　Conda 사용이 가능한 Windows PowerShell에서 프로젝트 루트로 이동
- **기존 환경**　아래 `coffee`를 사용 중인 환경 이름으로 변경
- **이미 활성화한 경우**　환경 생성·설치 생략 후 GPU와 패키지 경로 확인

```powershell
conda env list
conda activate coffee
```

<details>
<summary>새 PC에서만 진행할 Conda 환경 생성 및 라이브러리 설치</summary>

- **설치 기준**　Python 3.11, CUDA 12.6용 PyTorch 및 TorchVision
- **설치 순서**　Conda 환경 생성 → 활성화 → GPU용 패키지 설치 → 나머지 의존성 설치

```powershell
conda create -n coffee python=3.11 pip -y
conda activate coffee
python -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

</details>

**GPU와 패키지 경로 확인**

- `sys.executable` 출력에서 활성화한 Conda 환경의 Python 경로 확인
- `ultralytics.__file__` 출력에서 `DynamicDetect`를 포함한 프로젝트 내부 `ultralytics/` 경로 확인

```powershell
$env:YOLO_CONFIG_DIR = "$PWD\runs"
python -c "import sys; print(sys.executable)"
python -c "import torch, ultralytics; from ultralytics.nn.modules import DynamicDetect; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); print(ultralytics.__file__)"
```

<a id="dataset"></a>

### 1.2. 데이터셋 준비

- **데이터 배치**: 아래 구조에 맞춰 이미지와 라벨 압축 해제
- **경로 및 클래스 순서**: 저장소에 포함된 [data.yaml](dataset/data.yaml) 사용

```text
dataset/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

- **라벨 파일**　사진과 같은 이름의 `.txt` 파일에 열매당 한 줄씩 기록
- **라벨 형식**　`class_id x_center y_center width height`
- **좌표와 크기**　이미지 너비와 높이를 기준으로 정규화

<details>
<summary>다른 데이터 경로 지정 및 라벨 점검</summary>

- **외부 데이터셋**　`--data "D:/data/coffee/data.yaml"`로 지정. 폴더 안에 YAML이 하나라면 폴더 경로도 허용
- **상대 경로**　YAML의 `path`는 해당 YAML이 있는 폴더 기준
- **YAML이 없는 경우**　`images/train`과 `images/val` 또는 `train/images`와 `valid/images` 구조 자동 인식
- **클래스 순서 주의**　YAML이 없으면 `unripe, semi_ripe, ripe, overripe` 순서 적용. Roboflow 원본과 반대 순서이므로 원본 사용 시 `data.yaml` 유지
- **라벨 누락**　파일이 없는 사진은 배경으로 처리. 사진 안에서 일부 열매만 누락된 경우 직접 검수 필요
- **캐시 갱신**　라벨 수정 후 파일 크기가 같으면 이전 캐시가 남을 수 있어 학습 중지 → `train/labels.cache`와 `valid/labels.cache`를 다른 위치로 이동 → `--check` 재실행

</details>

### 1.3. 데이터셋과 모델 점검

```powershell
python train_coffee.py --device 0 --check
```

- **라벨 검사**　`Class IDs`와 `boxes per class ID`를 2.1절의 분포 표와 대조
- **모델 검사**　가중치 갱신 없이 학습·검증 각각 첫 배치 순전파
- **통과 기준**　출력에 무한대와 NaN이 없고 `Coffee check passed.` 표시
- **CPU 사용 시**　`--device 0`을 `--device cpu`로 변경

### 1.4. 처음부터 학습

```powershell
python train_coffee.py --device 0 --epochs 50 --batch 2 --imgsz 640 --patience 5 --name coffee_fresh
```

- **학습 시작**　기존 실험의 가중치와 옵티마이저 상태를 불러오지 않고 1에포크부터 시작
- **초기화**　EfficientNetV2-S 특징 추출기에 ImageNet 가중치 적용 후 검출 헤드와 함께 학습
- **가중치 저장**　첫 실행 시 `runs/weights/`에 다운로드. 전체 무작위 초기화는 `--scratch` 사용
- **조기 종료**　검증 mAP50–95가 처음 양수가 된 뒤 5에포크 연속 최고점 미갱신 시 종료. 비활성화 옵션은 `--patience 0`
- **실시간 그래프**　첫 검증 전 배치별 평균 손실 표시 → 검증 후 에포크별 손실, mAP, 정밀도·재현율·F1, 소요 시간 표시
- **결과 경로**　`runs/coffee/coffee_fresh/`에 저장. 이름 중복 시 자동 부여된 번호를 이후 명령에도 반영

### 1.5. 검증 결과와 그래프 확인

- **에포크별 검증**　매 에포크 종료 시 검증 지표 기록
- **최종 검증**　학습 완료 후 최적 모델 `best.pt` 재평가
- **그래프 재생성**　저장된 `results.csv`와 `args.yaml`을 사용해 학습 없이 `progress.png` 갱신

```powershell
python train_coffee.py --plot runs/coffee/coffee_fresh
```

| 실험 폴더 안의 파일 | 확인할 내용 |
| :--- | :--- |
| `progress.png`, `results.csv` | 에포크별 그래프와 지표 원본, 학습률 |
| `weights/best.pt`, `weights/last.pt` | 검증 mAP50–95가 가장 높은 모델과 마지막으로 저장한 모델 |
| `confusion_matrix.png`, `BoxPR_curve.png` | 숙도별 오분류와 정밀도·재현율 관계 |
| `args.yaml`, `experiment.yaml`, `coffee.yaml` | 학습 옵션, 초기화·증강·IRFS 설정, 실제 데이터 경로 |

- **결과 경로**　`runs/coffee/predict/`
- **사진 표시 항목**　열매별 바운딩 박스, 숙도 라벨, 예측 신뢰도

---

## 2. 데이터셋 구성 및 검증 결과

### 2.1. 데이터셋 출처와 숙도별 분포

- **출처**　[Roboflow coffee_fruit v3](https://universe.roboflow.com/strawberry-vnobp/coffee_fruit/dataset/3) 원본 분할
- **라이선스**　[데이터 설정](dataset/data.yaml)에 명시된 CC BY 4.0
- **집계 단위**　사진 수와 숙도별 열매 수(바운딩 박스)를 구분

| 데이터 구분 | 학습 (Train) | 검증 (Valid) | 테스트 (Test) | 합계 |
| :--- | ---: | ---: | ---: | ---: |
| **이미지** | 3,831 | 421 | 413 | **4,665** |
| ID 0 · 과숙 `overripe` | 7,679 | 1,080 | 1,122 | 9,881 |
| ID 1 · 완숙 `ripe` | 19,522 | 1,904 | 1,919 | 23,345 |
| ID 2 · 반숙 `semi_ripe` | 14,915 | 1,826 | 1,856 | 18,597 |
| ID 3 · 미숙 `unripe` | 9,929 | 874 | 952 | 11,755 |
| **바운딩 박스** | **52,045** | **5,684** | **5,849** | **63,578** |

### 2.2. 논문 설정과 프로젝트 기본값

| 항목 | 논문 표 1 및 본문 | 이 프로젝트의 기본값 |
| :--- | :--- | :--- |
| 학습 기간 / 입력 크기 | 50에포크 / 640 | 최대 50에포크 / 640, 조기 종료 대기 5에포크 |
| 배치 크기 | 64 | 실제 배치 2, 워밍업 후 보통 32회 그래디언트 누적 |
| 옵티마이저 / 초기 학습률 | AdamW / 0.001 | AdamW / 0.001 |
| Momentum / Weight decay | 0.937 / 0.003 | AdamW의 β₁ 0.937 / 0.003 |
| 데이터 증강 | Mosaic, MixUp, Copy-Paste | `gentle`에서 Mosaic 20%, MixUp과 Copy-Paste는 끔 |
| IRFS 임계값 | 0.005 | 0.005 |

- **GPU 메모리**　8GB 환경을 고려해 실제 배치 크기를 2로 설정
- **그래디언트 누적**　64장 단위로 가중치를 갱신해도 실제 배치 64와 배치 정규화 통계 및 워밍업 과정에 차이 발생
- **프로젝트에서 정한 사항**　백본 세부 모델, 동적 헤드 채널 수, 사전학습 여부, 증강 강도

<details>
<summary>사전학습 및 증강 세부 설정</summary>

- **사전학습**　EfficientNetV2-S의 `IMAGENET1K_V1` 가중치에서 분류층을 제외한 특징 추출기만 사용
- **입력 정규화**　모델 내부에서 RGB 채널별 평균과 표준편차 적용. 추론 시 별도 정규화 불필요
- **`--scratch`**　ImageNet 가중치와 전용 정규화 모두 비활성화

| 설정 | `gentle` (기본) | `original` |
| :--- | ---: | ---: |
| 색조 / 채도 / 밝기 변형 강도 | 0 / 0.05 / 0.10 | 0.01 / 0.25 / 0.25 |
| Mosaic 적용 확률 | 20% | 100% |
| MixUp 적용 확률 | 0% | 10% |
| Copy-Paste 설정값 | 0 | 0.5 |
| 커피 전용 대비 변화 / 노이즈 / 부분 가림 확률 | 모두 0% | 25% / 20% / 20% |
| 좌우 반전 확률 | 50% | 50% |

- **Copy-Paste 주의점**　열매 윤곽선이 없는 박스 라벨 특성상 배경도 함께 복사
- **[비교 실험 B와 C](TRAINING.md#조건별-비교-실험)**　ImageNet 초기화를 유지하고 증강 방식만 변경

</details>

### 2.3. IRFS 임계값에 따른 실제 반복 수

- **숙도별 빈도 `f`**　해당 숙도가 등장한 사진 비율과 전체 박스 중 해당 숙도의 비율의 기하평균
- **숙도별 반복 계수**　임계값 `t`에 대해 `max(1, √(t / f))` 적용
- **사진별 반복 계수**　사진에 등장한 숙도별 반복 계수 중 최댓값 사용

| 임계값 `t` | 과숙 | 완숙 | 반숙 | 미숙 | 에포크당 표본 | 배치 2 기준 스텝 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.005 (기본) | 1 | 1 | 1 | 1 | 3,831 | 1,916 |
| 0.30 | 1.063 | 1 | 1 | 1 | 3,946 | 1,973 |
| 0.40 | 1.227 | 1 | 1 | 1.076 | 4,357 | 2,179 |

- **기본값 0.005**　네 숙도 모두 반복 계수 1로 추가 반복 없음
- **임계값 0.40**　기본값 대비 에포크당 표본 526개 증가
- **분포 확인**　사진 단위로 반복하므로 함께 찍힌 다른 숙도의 박스 수도 증가. 학습 로그의 `weighted box shares before augmentation`에서 증강 전 예상 비중 확인

---

## 3. 파이썬 코드 구조 및 주요 CLI 명령어

### 3.1. 파이썬 모듈 구성

| 파일 | 주요 역할 |
| :--- | :--- |
| [train_coffee.py](train_coffee.py) | 명령행 옵션 처리 및 학습·점검·재개·그래프 생성·실험 비교 실행 |
| [coffee/__init__.py](coffee/__init__.py) | 프로젝트 루트 및 기본 데이터 경로 지정 |
| [coffee/data.py](coffee/data.py) | 데이터 경로·라벨 검사, 숙도별 박스 집계, 증강 및 IRFS 적용 |
| [coffee/trainer.py](coffee/trainer.py) | 모델 초기화, 데이터 로더 구성, 검증 및 학습 재개 시 조기 종료 상태 복원 |
| [coffee/results.py](coffee/results.py) | `results.csv` 기반 최적 에포크 및 소요 시간 계산, 실험별 지표 비교 |
| [coffee/progress.py](coffee/progress.py) | 진행 창, 터미널 예상 시간 및 `progress.png` 갱신 |

### 3.2. 자주 쓰는 옵션 (`train_coffee.py`)

| 옵션 | 사용 목적 |
| :--- | :--- |
| `--epochs 5 --name coffee_quick` | 5에포크만 학습해 초기 수렴 확인 |
| `--resume runs/coffee/coffee_fresh/weights/last.pt` | 도중에 멈춘 실험 재개. 정상 종료나 조기 종료 후 옵티마이저가 제거된 파일은 재개 불가 |
| `--model v11 --no-irfs` | 일반 YOLO11n과 비교. `v8`, `v9`, `v10`도 선택 가능 |
| `--scratch --augment original` | 기존 실험처럼 무작위 초기화와 기존 증강 적용 |
| `--irfs-threshold 0.40` | 학습 사진의 반복 횟수를 바꿔 클래스별 영향 확인 |
| `--no-window` | 터미널과 PNG로 진행 상황 확인. 실시간 창을 닫아도 학습 계속 |
| `--compare runs/coffee/coffee_fresh runs/coffee/coffee_scratch` | 두 실험이 끝난 뒤 각 실험의 최적 에포크 비교 |

- **[조건별 비교 실험](TRAINING.md#조건별-비교-실험)**　사전학습 → 증강 → IRFS 임계값 순으로 한 번에 한 조건씩 변경
- **Conda 사용 시**　별도 명령어 문서의 Python 실행 경로는 활성 환경의 `python`으로 대체. 비교 실험의 PowerShell 변수는 `$py = "python"`으로 설정

---

## 기술 스택 (Tech Stack)

- **실행 환경**　Conda · Python 3.11 · PyTorch 2.14.0+cu126 · TorchVision 0.29.0+cu126
- **모델**　Ultralytics YOLO11 · EfficientNetV2-S · DeformConv2d · DynamicDetect
- **데이터 처리와 시각화**　NumPy · OpenCV · Polars · Matplotlib · Tkinter

- **기반 소스**　[Ultralytics 8.4.105](https://github.com/ultralytics/ultralytics/tree/a7e7e65a3e4086c5d2104dca06f6593564eda1ae) · [AGPL-3.0 라이선스](LICENSE) 및 원본 소스 헤더 유지
- **커피 모델 구현**　[모델 구성](ultralytics/cfg/models/11/yolo11n-coffee.yaml) · [DynamicDetect](ultralytics/nn/modules/head.py#L267) · [모델 파서](ultralytics/nn/tasks.py#L2078)
