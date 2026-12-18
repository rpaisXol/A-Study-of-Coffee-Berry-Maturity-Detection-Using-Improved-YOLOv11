# 커피 열매 모델 학습 명령어

## 처음부터 학습하려면

프로젝트 폴더에서 **PowerShell**을 열고 아래 명령 한 줄을 실행합니다. 현재 사용 중인 가상환경과 데이터셋이 준비돼 있다면 설치 과정을 건너뛰어도 됩니다.

```powershell
.\.venv\Scripts\python.exe train_coffee.py --device 0 --epochs 50 --batch 2 --imgsz 640 --patience 5 --name coffee_fresh
```

**1에포크부터 시작합니다.** 이전 실험의 `best.pt`, `last.pt`와 옵티마이저 상태를 불러오지 않습니다. 기본값은 ImageNet으로 사전학습한 EfficientNetV2-S와 약한 증강(`gentle`)입니다. 검출 헤드는 무작위로 초기화하고 전체 모델을 함께 학습합니다.

- 학습 결과는 `runs/coffee/coffee_fresh/`에 저장합니다. 같은 이름이 있으면 번호가 붙습니다. 이후 명령의 폴더명도 실제 출력된 이름에 맞추세요.
- 최대 50에포크 동안 학습합니다. 검증 mAP50–95가 처음 양수가 된 뒤 5에포크 연속 최고점을 넘지 못하면 조기 종료합니다.
- 원본 분할을 그대로 사용합니다. 시작 로그의 `train: 3831 images`, `val: 421 images`와 `Coffee experiment` 설정을 확인하세요.
- 실시간 그래프 창을 닫아도 학습이 계속됩니다. 처음부터 창을 띄우지 않으려면 명령 끝에 `--no-window`를 추가합니다.

### 사전학습 없이 모든 가중치를 무작위로 시작하려면

기존 커피 학습 기록도, ImageNet 가중치도 사용하지 않습니다. 증강과 나머지 설정은 위 명령과 같습니다. **위 명령과 아래 명령 중 원하는 한 가지만 실행합니다.**

```powershell
.\.venv\Scripts\python.exe train_coffee.py --device 0 --epochs 50 --batch 2 --imgsz 640 --patience 5 --scratch --name coffee_scratch
```

## 학습 전에 짧게 확인하기

아래 세 줄은 각각 독립된 명령입니다. `--check`는 라벨을 검사하고 학습과 검증에서 각각 첫 배치만 모델에 통과시킵니다. 가중치를 갱신하지 않습니다.

```powershell
# GPU와 가상환경 확인
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

# 데이터 경로, 라벨, 모델 출력 확인
.\.venv\Scripts\python.exe train_coffee.py --device 0 --check

# 새로 5에포크만 학습해 초기 수렴 확인
.\.venv\Scripts\python.exe train_coffee.py --device 0 --epochs 5 --name coffee_quick
```

5에포크 실험은 자동으로 50에포크 실험에 연결되지 않습니다. 50에포크를 계획했다면 처음부터 첫 명령을 사용하세요.

## 중간에 멈춘 학습 이어서 실행하기

**중단된 실행에만** `--resume`을 사용합니다. 새 학습에는 필요하지 않습니다. 중단하기 전 한 에포크 이상 저장되었는지 확인하세요.

```powershell
.\.venv\Scripts\python.exe train_coffee.py --device 0 --resume runs/coffee/coffee_fresh/weights/last.pt --patience 5
```

마지막으로 저장한 에포크 다음부터 같은 실행 폴더에 이어서 기록합니다. `results.csv`, `coffee.yaml`, `experiment.yaml`, `weights/`를 함께 보관하세요. 정상 종료 또는 조기 종료 후 옵티마이저 상태가 제거된 파일로는 재개할 수 없습니다. 라벨이나 검증 분할을 바꾸면 새 실험을 시작하세요.

## 검증 결과와 그래프 확인하기

학습기가 매 에포크 검증하고 정상 종료 시 최적 모델을 다시 평가합니다.

| 확인할 파일 | 용도 |
| --- | --- |
| `progress.png` | 학습·검증 손실, mAP, 정밀도·재현율·F1, 에포크별 시간 |
| `results.csv` | 에포크별 지표와 학습률 |
| `weights/best.pt` | 검증 mAP50–95 기준 최적 모델 |
| `weights/last.pt` | 마지막으로 저장된 모델 |
| `args.yaml`, `experiment.yaml`, `coffee.yaml` | 학습 옵션, 커피 전용 옵션, 실제 데이터 경로 |
| `confusion_matrix.png`, `BoxPR_curve.png` | 최종 검증의 클래스 혼동과 정밀도·재현율 곡선 |

```powershell
# 학습 없이 CSV에서 그래프 다시 그리기
.\.venv\Scripts\python.exe train_coffee.py --plot runs/coffee/coffee_fresh

# 두 실험이 모두 끝났을 때 각 실험의 최적 에포크 비교
.\.venv\Scripts\python.exe train_coffee.py --compare runs/coffee/coffee_fresh runs/coffee/coffee_scratch

# 학습된 모델로 원본 검증 폴더의 사진 한 장을 추론
$env:YOLO_CONFIG_DIR = "$PWD\runs"
.\.venv\Scripts\python.exe -c "from pathlib import Path; from ultralytics import YOLO; p=next(Path('dataset/valid/images').glob('*.jpg')); YOLO('runs/coffee/coffee_fresh/weights/best.pt').predict(source=p, save=True, device=0)"
```

## 조건별 비교 실험

같은 분할과 시드를 유지하고 한 번에 한 조건만 바꿉니다. 아래 A~E를 모두 실행하면 총 25에포크입니다. C가 기본 설정입니다.

```powershell
$py = ".\.venv\Scripts\python.exe"
$common = @("train_coffee.py", "--device", "0", "--epochs", "5", "--batch", "2", "--imgsz", "640", "--seed", "0", "--patience", "5")

# A와 B는 ImageNet 초기화 효과를 비교합니다.
& $py @common --name A_scratch --scratch --augment original --irfs-threshold 0.005
& $py @common --name B_imagenet --augment original --irfs-threshold 0.005

# B와 C는 증강 방식을 비교합니다.
& $py @common --name C_gentle --augment gentle --irfs-threshold 0.005

# C, D, E는 IRFS 임계값을 비교합니다.
& $py @common --name D_irfs030 --augment gentle --irfs-threshold 0.30
& $py @common --name E_irfs040 --augment gentle --irfs-threshold 0.40
& $py train_coffee.py --compare runs/coffee/A_scratch runs/coffee/B_imagenet runs/coffee/C_gentle runs/coffee/D_irfs030 runs/coffee/E_irfs040
```

`--compare`는 각 실행에서 mAP50–95가 가장 높은 행의 지표를 함께 보여 줍니다. IRFS 임계값이 높아지면 에포크당 표본 수도 달라지므로 소요 시간도 비교하세요.

| 옵션 | 사용 방법 |
| --- | --- |
| `--model v11` | 일반 YOLO11n 비교군. `v8`, `v9`, `v10`도 지원합니다. |
| `--no-irfs` | 반복 샘플러를 끄고 일반 셔플을 사용합니다. `--irfs-threshold`와 동시에 사용하지 않습니다. |
| `--patience 0` | 조기 종료를 끕니다. |
| `--batch 1` | GPU 메모리가 부족할 때 실제 배치 크기를 줄입니다. |
| `--device cpu` | CUDA 없이 실행합니다. |
| `--data "D:/data/coffee/data.yaml"` | 다른 경로의 데이터셋을 지정합니다. |
| `--help` | 사용할 수 있는 옵션 전체를 확인합니다. |

## 새 PC에서 한 번만 준비하기

Python 3.11을 설치하고 압축을 푼 프로젝트 루트에서 실행합니다. 아래는 Windows와 CUDA 12.6용 PyTorch를 사용한 환경 기준입니다. 다른 CUDA 빌드나 CPU 환경은 해당 환경에 맞는 torch와 torchvision을 먼저 설치하세요.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

저장소에 커피 모델을 지원하는 `ultralytics/`가 들어 있습니다. 프로젝트 루트에서 로컬 소스를 불러오는지 확인합니다.

```powershell
.\.venv\Scripts\python.exe -c "import ultralytics; from ultralytics.nn.modules import DynamicDetect; print(ultralytics.__file__)"
```

데이터셋은 [Roboflow coffee_fruit v3](https://universe.roboflow.com/strawberry-vnobp/coffee_fruit/dataset/3)에서 YOLO 형식으로 준비하고 [폴더 구조](README.md#dataset)에 맞춥니다. 기본 모델의 ImageNet 가중치는 첫 실행에 내려받아 `runs/weights/`에 보관합니다. 이후 같은 파일을 재사용합니다.
