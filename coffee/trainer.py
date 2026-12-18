"""커피 열매 검출 모델의 학습과 검증을 담당합니다."""

import math
from collections import OrderedDict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import LOGGER, YAML

from . import ROOT
from .data import IRFSSampler, coffee_augment, inspect_labels, load_dataset_config
from .progress import CoffeeProgress
from .results import best_index


class CoffeeTrainer(DetectionTrainer):
    """Ultralytics의 검출 학습기에 EfficientNetV2 초기화, IRFS, 진행 그래프를 추가합니다."""

    def __init__(self, overrides, augmentation, irfs_threshold):
        """재개한 실험이라면 체크포인트에서 복원한 설정까지 반영해 기록합니다."""
        super().__init__(overrides=overrides)
        self.augmentation = augmentation
        self.irfs_threshold = irfs_threshold
        experiment = {
            "pretrained": self.args.pretrained,
            "augmentation": augmentation,
            "irfs_threshold": irfs_threshold,
        }
        YAML.save(self.save_dir / "experiment.yaml", experiment)
        LOGGER.info(f"Coffee experiment: {experiment}, seed={self.args.seed}, directory={self.save_dir}")

    def check_resume(self, overrides):
        """데이터를 옮긴 경우 --data로 지정한 경로에서 학습을 이어갑니다."""
        super().check_resume(overrides)
        if self.resume and "data" in overrides:
            self.args.data = overrides["data"]

    def get_model(self, cfg=None, weights=None, verbose=True):
        """모델을 조립하고 사전학습에 쓴 RGB 정규화를 첫 합성곱 앞에 넣습니다."""
        # 재개할 때는 여기서 last.pt에 저장한 커피 모델의 가중치까지 읽어 온다.
        model = super().get_model(cfg, weights, verbose)
        if self.args.pretrained:
            from torchvision.models import EfficientNet_V2_S_Weights
            from torchvision.transforms import Normalize

            spec = EfficientNet_V2_S_Weights.IMAGENET1K_V1
            # YAML의 첫 층은 TorchVision 래퍼이고 그 안의 m이 EfficientNetV2의 특징 추출기다.
            # 재개한 모델에 ImageNet 가중치를 다시 씌우면 그동안 학습한 백본이 초기화된다.
            features = model.model[0].m
            if weights is None:
                state = torch.hub.load_state_dict_from_url(
                    spec.url,
                    model_dir=str(ROOT / "runs" / "weights"),
                    map_location="cpu",
                    check_hash=True,
                    weights_only=True,
                )
                # 분류층은 빼고 특징 추출기만 가져온다. 래퍼 안에서는 features.0.0.weight가 0.0.weight에 해당한다.
                features.load_state_dict(
                    {k.removeprefix("features."): v for k, v in state.items() if k.startswith("features.")}
                )
                LOGGER.info(f"Loaded EfficientNetV2-S {spec.name} features. Training all backbone stages.")
            # YOLO가 0~1로 변환한 RGB에 ImageNet 평균과 표준편차를 적용한다.
            # 모델 안에 넣어 두면 추론 때도 같은 변환을 거친다. 기존 층 이름은 체크포인트와 맞아야 한다.
            transform = spec.transforms()
            stem = OrderedDict(normalize=Normalize(transform.mean, transform.std))
            stem.update(features[0].named_children())
            features[0] = torch.nn.Sequential(stem)
        return model

    def train(self, window=False):
        """학습 시작, 검증 배치 처리, 체크포인트 저장 시점에 진행 창을 갱신합니다."""
        # 검증 중에도 창을 닫을 수 있도록 배치가 끝날 때마다 Tk 이벤트를 처리한다.
        self.monitor = CoffeeProgress(self.save_dir, self.epochs, self.args.patience, window)
        self.add_callback("on_train_start", self.monitor.start)
        self.add_callback("on_val_batch_end", self.monitor.pump)
        self.add_callback("on_model_save", self.monitor.saved)
        try:
            super().train()
        finally:
            self.monitor.close()

    def progress_string(self):
        """학습 전체와 현재 에포크의 남은 시간을 구분해 진행 막대 위에 표시합니다."""
        return "\nEpoch   Mean loss   Training ETA   |   Batch progress, speed, elapsed < epoch ETA"

    def _batch_description(self, batch, i):
        """배치 번호를 화면에서 1부터 세도록 바꿔 진행 상황을 전달합니다."""
        return self.monitor.batch(self, i + 1)

    def resume_training(self, ckpt):
        """학습을 멈추기 전까지 최고점을 넘지 못한 기간도 조기 종료에 반영합니다."""
        # 18에포크에서 최고점을 찍고 21에포크에서 중단했다면 이미 3에포크를 기다린 셈이다.
        # patience가 5라면 재개 후 2에포크 안에 기록을 경신해야 학습이 이어진다.
        super().resume_training(ckpt)
        if self.resume:
            history = ckpt["train_results"]
            self.stopper.best_epoch = history["epoch"][best_index(history)]
            self.stopper.best_fitness = self.best_fitness

    def get_dataset(self):
        """체크포인트가 이번 실험의 데이터 설정을 가리키도록 경로를 저장합니다."""
        source = self.args.data
        self.args.data = str(self.save_dir / "coffee.yaml")
        return load_dataset_config(source, self.args.data)

    def build_dataset(self, img_path, mode="train", batch=None):
        """분할별 라벨을 확인하고 학습 사진에 한해 IRFS 통계와 추가 증강을 준비합니다."""
        dataset = super().build_dataset(img_path, mode, batch)
        counts = inspect_labels(dataset, mode, self.args.copy_paste)
        # 두 분할이 같은 파일을 가리키면 중단한다. Roboflow가 별도 파일로 내보낸 변형본은 원본 분할을 따른다.
        files = {Path(f).resolve() for f in dataset.im_files}
        if mode == "train":
            self.train_files = files
            self.counts = counts
            if self.augmentation == "original":
                # Format에서 텐서로 바꾸기 직전까지는 이미지가 NumPy 배열이라 픽셀을 직접 다룰 수 있다.
                dataset.transforms.insert(-1, coffee_augment)
        elif overlap := files & self.train_files:
            raise ValueError(f"Image shared by train and val: {next(iter(overlap))}")
        return dataset

    def get_dataloader(self, dataset_path, batch_size=16, rank=-1, mode="train"):
        """학습에는 선택한 샘플러를 쓰고 검증에서는 모든 사진을 한 번씩 평가합니다."""
        if mode == "val":
            return super().get_dataloader(dataset_path, batch_size, rank, mode)
        dataset = self.build_dataset(dataset_path, mode, batch_size)
        sampler = IRFSSampler(self.counts, self.irfs_threshold) if self.irfs_threshold else None
        # 배치가 2장이면 워밍업 후 32개 배치의 그래디언트를 모아 가중치를 한 번 갱신한다.
        # 사진이 64장보다 적은 시험에서는 한 에포크 안에 갱신이 일어나도록 누적 횟수를 줄인다.
        self.args.nbs = min(64, math.ceil(len(dataset) / batch_size) * batch_size)
        LOGGER.info(f"Batch {batch_size}, target batch after warmup: {self.args.nbs}")
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            # IRFS가 인덱스를 직접 섞으므로 DataLoader의 shuffle과 함께 쓸 수 없다.
            shuffle=sampler is None,
            collate_fn=dataset.collate_fn,
            pin_memory=self.device.type == "cuda",
        )

    def validate(self):
        """검증 기록에 F1과 세 손실 항목의 합을 추가합니다."""
        # 평균 정밀도와 평균 재현율로 F1을 한 번 계산한다. 클래스별 F1을 평균한 값과는 차이가 난다.
        # best.pt 선택과 조기 종료에는 검증기가 반환한 fitness를 그대로 쓴다.
        metrics, fitness = super().validate()
        p, r = metrics["metrics/precision(B)"], metrics["metrics/recall(B)"]
        metrics["metrics/F1(B)"] = 2 * p * r / (p + r) if p + r else 0.0
        metrics["val/total_loss"] = sum(v for k, v in metrics.items() if k.startswith("val/") and k.endswith("_loss"))
        return metrics, fitness

    def check(self):
        """가중치 갱신 없이 학습과 검증의 첫 배치에서 출력 크기와 유한값을 확인합니다."""
        self.setup_model()
        train = self.get_dataloader(self.data["train"], self.batch_size)
        val = self.get_dataloader(self.data["val"], self.batch_size, mode="val")
        model = self.model.to(self.device).eval()
        with torch.no_grad():
            for split, loader in (("train", train), ("val", val)):
                batch = self.preprocess_batch(next(iter(loader)))
                # 640×640 입력에서 후보는 80² + 40² + 20² = 8,400개다. 각 후보에 좌표 4개와 숙도 점수 4개가 있다.
                # 검증 배치는 패딩 크기에 따라 후보 수가 달라질 수 있다.
                pred = model(batch["img"])[0]
                if not torch.isfinite(pred).all():
                    raise ValueError(f"{split}: non-finite predictions")
                LOGGER.info(f"{split}: {tuple(batch['img'].shape)} -> {tuple(pred.shape)}")
        LOGGER.info("Coffee check passed.")
