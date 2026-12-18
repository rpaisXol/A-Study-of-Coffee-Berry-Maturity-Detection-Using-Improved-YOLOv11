"""커피 실험에서 공통으로 쓰는 프로젝트 경로입니다."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 다른 폴더에서 실행해도 저장소에 있는 data.yaml을 찾도록 경로를 잡는다.
DEFAULT_DATA = ROOT / "dataset" / "data.yaml"
