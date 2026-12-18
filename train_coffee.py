"""커피 열매 숙도 검출 모델을 학습하거나 저장된 실험 결과를 확인합니다.

데이터와 모델을 먼저 점검하려면 --check, 중단한 학습을 이어가려면 --resume을 사용하세요.
"""

import argparse
import os
from pathlib import Path

from coffee import DEFAULT_DATA, ROOT

# Ultralytics가 import 시점에 설정 경로를 읽는다. 외부에서 지정한 경로가 있으면 그대로 둔다.
if __name__ == "__main__" and "YOLO_CONFIG_DIR" not in os.environ:
    (ROOT / "runs").mkdir(exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(ROOT / "runs")

import torch

from coffee.data import AUGMENTATIONS
from coffee.progress import CoffeeProgress
from coffee.results import compare_runs
from coffee.trainer import CoffeeTrainer
from ultralytics.utils import NUM_THREADS, YAML

MODELS = {"coffee": "yolo11n-coffee", "v8": "yolov8n", "v9": "yolov9s", "v10": "yolov10n", "v11": "yolo11n"}


def parse_args():
    """실행할 작업을 정하고 배치 크기, 입력 해상도, 체크포인트 경로를 확인합니다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help=f"Local YOLO directory or dataset YAML (default: {DEFAULT_DATA})")
    parser.add_argument("--model", choices=MODELS, default="coffee")
    parser.add_argument("--scratch", action="store_true", help="Skip ImageNet initialization for the coffee backbone")
    parser.add_argument("--augment", choices=AUGMENTATIONS, help="Coffee defaults to gentle, other models to original")
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--no-irfs", action="store_true")
    sampling.add_argument("--irfs-threshold", type=float, help="IRFS t in (0, 1]. Paper default 0.005, trial 0.40")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", help="Experiment subdirectory under --project")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check splits, train augmentation and forward pass only")
    mode.add_argument("--resume", type=Path, help="Continue an interrupted run from its weights/last.pt")
    mode.add_argument("--plot", type=Path, help="Plot a run directory without training")
    mode.add_argument("--compare", nargs="+", type=Path, help="Compare runs at their best validation mAP50-95")
    parser.add_argument(
        "--patience", type=int, default=5, help="Epochs without a higher validation mAP50-95 (0 disables)"
    )
    parser.add_argument("--no-window", action="store_true", help="Use terminal and PNG output only")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, help="Training resolution (default: 640)")
    parser.add_argument("--batch", type=int, choices=[1, 2, 4, 8, 16, 32, 64], help="Batch size (default: 2)")
    parser.add_argument("--device", default="", help="One CUDA index or cpu")
    parser.add_argument("--project", default="runs/coffee")
    args = parser.parse_args()
    if args.patience < 0:
        parser.error("--patience must be nonnegative.")
    if args.irfs_threshold is not None and not 0 < args.irfs_threshold <= 1:
        parser.error("--irfs-threshold must be in (0, 1].")
    if args.resume and (args.resume.name != "last.pt" or not args.resume.is_file()):
        parser.error("--resume requires an existing weights/last.pt")
    if "," in args.device or (args.imgsz is not None and (args.imgsz < 64 or args.imgsz % 32)) or args.epochs < 1:
        parser.error("Use one device, positive epochs and a multiple of 32 for imgsz (minimum 64).")
    return parser, args


def create_trainer(parser, args):
    """새 실험의 기본값이나 중단 당시의 설정으로 학습기를 만듭니다."""
    # 비교용 YOLO 모델은 백본 구조가 달라 EfficientNetV2 가중치를 쓸 수 없다.
    coffee = args.model == "coffee"
    pretrained = coffee and not args.scratch
    augmentation = args.augment or ("gentle" if coffee else "original")
    threshold = None if args.no_irfs else args.irfs_threshold or 0.005
    if args.resume:
        if args.scratch or args.augment or args.irfs_threshold is not None:
            parser.error(
                "Resume restores the saved experiment. Start a new run to change initialization, augmentation or IRFS."
            )
        run = args.resume.resolve().parents[1]
        # weights/last.pt에는 Ultralytics 옵션이, 같은 실험의 experiment.yaml에는 증강 방식과 IRFS 설정이 남아 있다.
        settings = run / "experiment.yaml"
        if settings.exists():
            saved = YAML.load(settings)
            augmentation, threshold = saved["augmentation"], saved["irfs_threshold"]
            if args.no_irfs and threshold is not None:
                parser.error("The saved run uses IRFS. Omit --no-irfs to resume it.")
        else:
            augmentation = "original"
            # 초기 실험은 폴더명 끝에 _plain을 붙여 일반 셔플을 쓴 경우를 표시했다.
            threshold = None if args.no_irfs or "_plain" in run.name else 0.005
        # 생략한 옵션까지 기본값으로 채우면 재개 시 원래 배치 크기와 해상도가 바뀔 수 있다.
        inputs = {k: v for k, v in vars(args).items() if k in ("data", "batch", "imgsz") and v is not None}
        inputs["save_dir"] = str(run)
    else:
        inputs = {"data": args.data or str(DEFAULT_DATA), "batch": args.batch or 2, "imgsz": args.imgsz or 640}
    name = args.name or (args.model + ("_irfs" if threshold else "_plain"))
    torch.set_num_threads(NUM_THREADS)
    return CoffeeTrainer(
        augmentation=augmentation,
        irfs_threshold=threshold,
        overrides={
            "model": MODELS[args.model] + ".yaml",
            **inputs,
            "device": args.device,
            "project": str(Path(args.project).resolve()),
            "name": name + ("_check" if args.check else ""),
            "seed": args.seed,
            "epochs": args.epochs,
            "patience": args.patience,
            "resume": str(args.resume.resolve()) if args.resume else False,
            "nbs": 64,
            # 논문 표 1의 momentum 값은 AdamW에서 beta1로 쓰인다.
            "optimizer": "AdamW",
            "lr0": 0.001,
            "momentum": 0.937,
            "weight_decay": 0.003,
            "warmup_bias_lr": 0.0,
            "pretrained": pretrained,
            "amp": False,
            "workers": 0,
            **AUGMENTATIONS[augmentation],
            "close_mosaic": 0,
            "fliplr": 0.5,
        },
    )


def main():
    """저장된 결과만 볼 때는 모델과 데이터 로더를 만들지 않습니다."""
    parser, args = parse_args()
    if args.compare:
        compare_runs(args.compare)
    elif args.plot:
        CoffeeProgress.plot_run(args.plot)
    else:
        trainer = create_trainer(parser, args)
        if args.check:
            trainer.check()
        else:
            trainer.train(window=not args.no_window and (os.name == "nt" or bool(os.environ.get("DISPLAY"))))


if __name__ == "__main__":
    main()
