"""YOLO 라벨에서 숙도별 열매 수를 세고 학습에 쓸 사진을 뽑습니다."""

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Sampler

from ultralytics.data.utils import check_det_dataset
from ultralytics.utils import LOGGER, YAML
from ultralytics.utils.ops import xywh2xyxy

# YAML이 없을 때만 이 순서를 쓴다. Roboflow 원본은 0번이 과숙이므로 data.yaml의 names를 우선한다.
NAMES = ("unripe", "semi_ripe", "ripe", "overripe")

# 과숙과 완숙은 색 차이가 작아 gentle에서는 색조를 고정한다.
# 기존 실험과 같은 original 설정에서는 coffee_augment도 함께 적용한다.
AUGMENTATIONS = {
    "original": {"mosaic": 1.0, "mixup": 0.1, "copy_paste": 0.5, "hsv_h": 0.01, "hsv_s": 0.25, "hsv_v": 0.25},
    "gentle": {"mosaic": 0.2, "mixup": 0.0, "copy_paste": 0.0, "hsv_h": 0.0, "hsv_s": 0.05, "hsv_v": 0.10},
}


class IRFSSampler(Sampler):
    """희귀한 숙도의 열매가 찍힌 사진을 더 자주 뽑는 IRFS 샘플러입니다."""

    def __init__(self, counts: np.ndarray, threshold: float = 0.005):
        """사진별·숙도별 박스 수로 논문 식 (2)의 반복 계수를 구합니다."""
        # counts의 한 행은 사진 한 장이다. 과숙 열매가 10개 찍혀도 출현 사진은 1장, 박스는 10개로 센다.
        # 두 비율의 기하평균을 쓰면 한 사진에 열매가 몰린 경우도 빈도에 반영된다.
        present = counts > 0
        frequency = np.sqrt(present.mean(0) * counts.sum(0) / counts.sum())
        # 한 번도 등장하지 않은 숙도는 뽑을 사진이 없으므로 0으로 나누지 않게 처리한다.
        factors = np.sqrt(threshold / np.where(frequency > 0, frequency, 1)).clip(min=1)
        # 한 사진에 여러 숙도가 섞이면 가장 드문 숙도에 맞춰 사진 전체를 반복한다.
        self.repeats = torch.from_numpy(np.where(present, factors, 1).max(1))
        # 과숙 사진을 더 뽑으면 곁에 있는 완숙 열매도 함께 늘어난다. 로그에는 증강 전 예상 비율을 남긴다.
        expected = self.repeats.numpy() @ counts
        LOGGER.info(
            f"IRFS t={threshold}, frequencies={frequency.round(4)}, class factors={factors.round(4)}, "
            f"images with factor > 1: {int((self.repeats > 1).sum())}/{len(counts)}, "
            f"samples/epoch={len(self)}, weighted box shares before augmentation={(expected / expected.sum()).round(4)}"
        )

    def __iter__(self):
        """반복 횟수의 정수 부분은 그대로 쓰고 소수 부분은 매 에포크 다시 추첨합니다."""
        # 계수가 [1.7, 1.3, 1.0]이면 세 장을 한 번씩 뽑은 뒤 한 자리가 남는다.
        # 이때 첫 사진이 한 번 더 뽑힐 확률은 70%, 두 번째 사진은 30%다.
        n = self.repeats.long()
        extra = len(self) - int(n.sum())
        if extra:
            n[torch.multinomial(self.repeats - n, extra, replacement=False)] += 1
        # 파일을 복제할 필요 없이 같은 인덱스를 여러 번 넘기면 매번 새로 증강된다.
        indices = torch.arange(len(n)).repeat_interleave(n)
        return iter(indices[torch.randperm(len(indices))].tolist())

    def __len__(self):
        """배치 수를 미리 계산할 수 있도록 에포크마다 같은 수의 표본을 뽑습니다."""
        return round(self.repeats.sum().item())


def coffee_augment(labels):
    """original 설정에서 대비 변화, 노이즈, 부분 가림을 각각 독립적으로 적용합니다."""
    # uint8에서는 127 - 128이 -1 대신 255가 된다. 대비를 조절할 때만 실수로 바꾼다.
    image = labels["img"]
    if random.random() < 0.25:
        image = ((image.astype(np.float32) - 128) * random.uniform(0.85, 1.15) + 128).clip(0, 255).astype(np.uint8)
    if random.random() < 0.2:
        image = (image + np.random.normal(0, 5, image.shape)).clip(0, 255).astype(np.uint8)
    if random.random() < 0.2:
        # 작은 정사각형으로 사진 일부만 가린다. 열매 위치는 그대로여서 박스 좌표도 유지한다.
        h, w = image.shape[:2]
        size = random.randint(1, min(h, w) // 10)
        x, y = random.randint(0, w - size), random.randint(0, h - size)
        image[y : y + size, x : x + size] = 114
    labels["img"] = image
    return labels


def load_dataset_config(source, destination):
    """데이터 경로와 라벨 순서를 확인하고 이번 실험에서 쓸 YAML을 저장합니다."""
    # 한 폴더에 여러 버전의 설정이 있으면 사용자가 지정한 파일만 읽는다.
    source = Path(source).expanduser().resolve(strict=True)
    if source.is_dir():
        configs = [p for p in source.iterdir() if p.suffix.lower() in {".yaml", ".yml"} and p.is_file()]
        if len(configs) > 1:
            raise ValueError(f"Multiple YAML files in {source}. Pass the dataset YAML directly with --data.")
        if configs:
            source = configs[0]
    if source.is_file():
        config = YAML.load(source)
        # 설정 사본은 runs 아래에 저장된다. 복사하기 전에 원본 YAML 기준으로 상대 경로를 풀어 둔다.
        config["path"] = str((source.parent / (config.get("path") or ".")).resolve())
        config.pop("download", None)
    else:
        # 내보내기 도구에 따라 images/train 또는 train/images로 저장되며 검증 폴더 이름도 val과 valid가 섞인다.
        config = {"path": str(source), "names": list(NAMES)}
        for split, aliases in (("train", ["train"]), ("val", ["val", "valid"])):
            paths = [p for s in aliases for p in (f"images/{s}", f"{s}/images") if (source / p).is_dir()]
            if len(paths) != 1:
                raise ValueError(f"Expected one {split} image directory under {source}, found {paths}. Supply a YAML.")
            config[split] = paths[0]
    # 원본 data.yaml은 그대로 두고 실험 폴더의 사본으로 경로를 검사한다.
    YAML.save(destination, config)
    data = check_det_dataset(destination, autodownload=False)
    # semi-ripe와 semi_ripe는 같은 이름으로 본다. 비교할 때만 정렬해야 실제 라벨 ID가 보존된다.
    names = [s.lower().replace("_", "").replace("-", "").replace(" ", "") for s in data["names"].values()]
    if sorted(names) != sorted(s.replace("_", "") for s in NAMES) or data["channels"] != 3:
        raise ValueError(f"Expected RGB and four classes {NAMES}, got {data['names']}")
    LOGGER.info(f"Class IDs: {data['names']}")
    return data


def inspect_labels(dataset, mode, copy_paste):
    """라벨을 검사하고 각 사진의 박스 수를 클래스 ID 순서로 반환합니다."""
    # 로더가 손상된 파일을 건너뛴 채로 실험을 진행하면 분할별 표본 수가 달라진다.
    if len(dataset.label_files) != len(dataset):
        raise ValueError(f"{mode}: corrupt images or labels were skipped. Fix the scan warnings above.")
    counts = []
    for label in dataset.labels:
        cls = label["cls"].ravel()
        # 박스 형식은 [중심 x, 중심 y, 너비, 높이]. 중심 좌표는 0일 수 있지만 너비와 높이는 양수여야 한다.
        boxes = label["bboxes"]
        if (cls != cls.astype(int)).any() or (boxes[:, 2:] <= 0).any() or (boxes < 0).any() or (boxes > 1).any():
            raise ValueError(f"Invalid class ID or normalized box: {label['im_file']}")
        # 특정 숙도가 없는 사진도 네 칸을 유지해야 열별 합계가 클래스별 박스 수가 된다.
        counts.append(np.bincount(cls.astype(int), minlength=4))
        if mode == "train" and copy_paste and len(boxes) and not len(label["segments"]):
            # 박스 라벨에는 열매의 윤곽이 없어 네 모서리로 Copy-Paste 영역을 잡는다.
            # 이 방식은 사각형 안의 배경도 함께 복사한다.
            corners = xywh2xyxy(boxes)[:, [0, 1, 2, 1, 2, 3, 0, 3]]
            label["segments"] = list(corners.reshape(-1, 4, 2))
    counts = np.stack(counts)
    LOGGER.info(f"{mode}: {len(dataset)} images, boxes per class ID: {counts.sum(0).tolist()}")
    # 라벨 파일 자체가 없으면 배경으로 처리된다. 사진 속 일부 열매만 빠진 경우는 직접 확인해야 한다.
    missing = sum(not Path(f).is_file() for f in dataset.label_files)
    if missing:
        LOGGER.warning(f"{mode}: {missing} missing label files treated as background. Check the labels directory.")
    if not counts.any():
        raise ValueError(f"{mode}: no labeled berries. Check the matching labels directory.")
    if (counts.sum(0) == 0).any():
        LOGGER.warning(f"{mode}: missing class IDs {np.flatnonzero(counts.sum(0) == 0).tolist()}")
    return counts
