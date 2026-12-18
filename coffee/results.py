"""학습 기록에서 실험별 최고 점수와 그래프에 쓸 값을 읽습니다."""

from datetime import timedelta

import numpy as np
import polars as pl

# (B)는 바운딩 박스 지표다. 재개, 실험 비교, 그래프 모두 best.pt와 같은 기준을 쓴다.
SCORE = "metrics/mAP50-95(B)"


def duration(seconds):
    """초 단위 시간을 시·분·초로 바꾸고 24시간이 넘으면 일수도 표시합니다."""
    return str(timedelta(seconds=max(0, round(seconds))))


def best_index(history):
    """최고점을 처음 기록한 행을 찾습니다. 아직 점수가 모두 0이면 마지막 행을 씁니다."""
    scores = np.asarray(history[SCORE])
    return int(scores.argmax()) if scores.max() > 0 else len(scores) - 1


def read_history(run):
    """첫 몇 에포크의 점수가 모두 0이어도 이후 소수점 값이 읽히도록 CSV 전체에서 자료형을 추론합니다."""
    return pl.read_csv(run / "results.csv", infer_schema_length=None).to_dict(as_series=False)


def compare_runs(runs):
    """실험마다 mAP50–95가 가장 높았던 에포크의 지표를 한 줄로 출력합니다."""
    print("Run                       Best/Total   Precision    Recall     mAP50  mAP50-95   Val loss")
    for run in runs:
        history = read_history(run)
        i = best_index(history)
        best = {k: v[i] for k, v in history.items()}
        print(
            f"{run.name:25} {best['epoch']:4}/{len(history['epoch']):<5} {best['metrics/precision(B)']:9.2%} "
            f"{best['metrics/recall(B)']:9.2%} {best['metrics/mAP50(B)']:9.2%} {best[SCORE]:9.2%} "
            f"{best['val/total_loss']:10.4f}"
        )


def chart_data(history, epochs, patience_limit, stopped):
    """에포크별 기록을 진행 창의 요약 문구와 그래프 네 개로 나눕니다."""
    h = {key: np.asarray(values) for key, values in history.items()}
    x = h["epoch"]
    # time은 누적 시간이라 앞뒤 행의 차이가 한 에포크에 걸린 시간이다.
    # 재개 직후 타이머가 초기화돼 차이가 음수라면 새로 기록한 시간만 쓴다.
    seconds = np.diff(h["time"], prepend=0)
    seconds = np.where(seconds < 0, h["time"], seconds)
    # 최고점을 처음 찍은 뒤 몇 에포크가 지났는지 표시한다. 실제 종료는 학습기의 EarlyStopping이 결정한다.
    best = best_index(h)
    wait = int(x[-1] - x[best])
    remaining = max(0, epochs - x[-1])
    # 여기서는 검증까지 끝난 에포크들의 평균을 쓴다. 학습 중에는 batch()가 현재 처리 속도로 다시 추정한다.
    eta = duration(seconds.mean() * remaining)
    state = (
        "Complete"
        if not remaining
        else "Early stop"
        if stopped or (patience_limit and wait >= patience_limit)
        else f"ETA to {epochs}  {eta}"
    )
    status = f"Epoch {x[-1]}/{epochs}     Elapsed {duration(seconds.sum())}     {state}"
    patience = f"{wait}/{patience_limit}" if patience_limit else "off"
    detail = (
        f"Best mAP50-95  {h[SCORE][best]:.2%} at epoch {x[best]}     "
        f"Best mAP50  {max(h['metrics/mAP50(B)']):.2%} at epoch {x[np.argmax(h['metrics/mAP50(B)'])]}     "
        f"Patience  {patience}"
    )
    # 검증 손실은 CSV에 합계가 있다. 학습 손실도 같은 기준으로 비교하려고 box, cls, DFL을 더한다.
    train_loss = sum(v for k, v in h.items() if k.startswith("train/") and k.endswith("_loss"))
    panels = [
        ("Total loss", [("Train", train_loss), ("Val", h["val/total_loss"])]),
        ("Detection accuracy", [("mAP50", h["metrics/mAP50(B)"]), ("mAP50-95", h[SCORE])]),
        ("Validation", [(k, h[f"metrics/{k}(B)"]) for k in ("precision", "recall", "F1")]),
        ("Minutes per epoch", [("Duration", seconds / 60)]),
    ]
    return status, detail, x, panels
