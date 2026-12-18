"""학습 중에는 진행 창을 갱신하고, 검증이 끝나면 같은 그래프를 progress.png에 저장합니다."""

from __future__ import annotations

from time import time

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from ultralytics.utils import LOGGER, YAML

from .results import chart_data, duration, read_history

COLORS = ("#04776c", "#c65422", "#4165ab")


class CoffeeProgress:
    """Ultralytics가 자체 그래프를 닫아도 진행 창이 유지되도록 Figure를 따로 관리합니다."""

    def __init__(self, directory, epochs, patience, window=False):
        """진행 상황을 적을 두 줄과 에포크별 그래프를 그릴 네 칸을 준비합니다."""
        self.path = directory / "progress.png"
        self.epochs, self.patience = epochs, patience
        self.figure = Figure(figsize=(11.6, 7.4), dpi=100, facecolor="#f6f8fa")
        # chart_data()가 돌려주는 순서대로 위쪽에는 손실과 mAP, 아래쪽에는 검증 지표와 소요 시간을 그린다.
        self.axes = self.figure.subplots(2, 2).ravel()
        self.figure.subplots_adjust(left=0.085, right=0.969, bottom=0.085, top=0.77, hspace=0.53, wspace=0.23)
        self.status = self.figure.text(0.045, 0.929, "", fontsize=17, weight="bold", color="#163047")
        self.detail = self.figure.text(0.045, 0.878, "", fontsize=11, color="#42576b")
        self.root = None
        self.next_draw = 0
        # 기본 캔버스는 화면 없이도 PNG를 만들 수 있다. 창을 열 때만 Tk 캔버스로 바꾼다.
        FigureCanvasAgg(self.figure)
        self.window = window

    @classmethod
    def plot_run(cls, run):
        """저장한 설정과 results.csv로 해당 실험의 progress.png를 다시 그립니다."""
        cfg = YAML.load(run / "args.yaml")
        monitor = cls(run, cfg["epochs"], cfg["patience"])
        monitor.draw(read_history(run))
        print(monitor.status.get_text(), monitor.detail.get_text(), monitor.path, sep="\n")

    def open_window(self):
        """실시간 창을 엽니다. Tk를 사용할 수 없는 환경에서는 파일로만 저장합니다."""
        try:
            import tkinter as tk

            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        except ImportError:
            LOGGER.warning(f"Tk is unavailable. Saving training graphs to {self.path}")
            return

        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            LOGGER.warning(f"Cannot open live graph ({error}). Saving to {self.path}")
            return
        self.root.title("Coffee YOLO11  |  Training monitor")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        canvas = FigureCanvasTkAgg(self.figure, master=self.root)
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def close(self, *_):
        """창을 닫은 뒤에도 다음 에포크의 그래프를 저장하도록 파일용 캔버스로 돌아갑니다."""
        if self.root is not None:
            self.root.destroy()
            self.root = None
            FigureCanvasAgg(self.figure)

    def pump(self, *_):
        """배치 사이에 밀린 창 이벤트를 처리합니다."""
        if self.root is not None:
            # mainloop()를 호출하면 창을 닫을 때까지 학습이 멈춘다.
            self.root.update()

    def batch(self, trainer, step):
        """이번 에포크의 평균 손실과 남은 학습 시간을 진행 막대에 표시합니다."""
        self.pump()
        now = time()
        n = len(trainer.train_loader)
        # epoch는 0부터, step은 1부터 시작한다. 세 번째 에포크의 절반까지 왔다면 done은 2.5다.
        fraction = min(step / n, 1)
        done = trainer.epoch + fraction
        elapsed = now - trainer.train_time_start
        # 재개할 때 타이머도 다시 시작하므로 이번 실행에서 처리한 분량만 속도 계산에 넣는다.
        # 첫 검증 전에는 검증 시간이 빠져 있어 예상 종료 시각이 이르게 잡힐 수 있다.
        eta = elapsed * (trainer.epochs - done) / (done - trainer.start_epoch)
        # tloss는 이번 에포크에서 지금까지 처리한 배치들의 평균이다. 터미널에는 합계를, 창에는 세부 항목도 표시한다.
        losses = {key: float(value) for key, value in trainer.tloss.items()}
        loss = sum(losses.values())
        epoch = f"{trainer.epoch + 1}/{trainer.epochs}"
        # 매 배치마다 그래프를 그리면 학습이 느려져서 화면 갱신만 2초 간격으로 제한한다.
        if self.root is not None and now >= self.next_draw:
            self.next_draw = now + 2
            self.status.set_text(f"Epoch {epoch}     Batch {step}/{n}  ({fraction:.0%})     Loss {loss:.3f}")
            parts = "    ".join(f"{key.replace('_loss', '')} {v:.3f}" for key, v in losses.items())
            self.detail.set_text(
                f"Session {duration(elapsed)}     ETA {duration(eta)}     {parts}     "
                f"GPU {trainer._get_memory():.2f} GB     LR {trainer.optimizer.param_groups[0]['lr']:.3g}"
            )
            # 처음에는 검증 기록이 없어 배치별 손실을 그린다. 첫 검증부터는 가로축을 에포크로 바꾼다.
            if trainer.epoch == 0:
                self.steps.append(step)
                self.losses.append(loss)
                self.curve.set_data(self.steps, self.losses)
                self.axes[0].relim()
                self.axes[0].autoscale_view()
            self.figure.canvas.draw_idle()
        return f"{epoch} Loss {loss:.3f} ETA {duration(eta)}"

    def start(self, trainer):
        """재개한 실험은 이전 곡선을 불러오고 새 실험은 첫 배치부터 손실을 그립니다."""
        if self.window:
            self.open_window()
        if trainer.start_epoch:
            self.draw(trainer.read_results_csv())
        else:
            self.status.set_text(f"Epoch 1/{self.epochs}    Preparing batches")
            self.steps, self.losses = [], []
            (self.curve,) = self.axes[0].plot([], [], color=COLORS[0], marker=".", lw=2)
            self.axes[0].set(title="Running mean loss", xlabel="Batch")
            for ax, title in zip(
                self.axes[1:], ("Detection accuracy", "Precision / Recall / F1", "Epoch time"), strict=True
            ):
                ax.set_title(title, loc="left")
                ax.set_axis_off()
                ax.text(0.5, 0.5, "Waiting for first validation", ha="center", color="#607487")
        self.pump()

    def saved(self, trainer):
        """체크포인트에 해당하는 에포크까지 CSV를 읽어 그래프와 로그를 갱신합니다."""
        self.draw(trainer.read_results_csv(), stopped=trainer.stop)
        LOGGER.info(f"\n{self.status.get_text()}\n{self.detail.get_text()}\nGraph: {self.path}")
        self.pump()

    def draw(self, history, stopped=False):
        """완료한 에포크를 기준으로 요약과 그래프를 다시 그려 저장합니다."""
        status, detail, x, panels = chart_data(history, self.epochs, self.patience, stopped)
        self.status.set_text(status)
        self.detail.set_text(detail)
        for idx, (ax, (title, lines)) in enumerate(zip(self.axes, panels, strict=True)):
            ax.clear()
            ax.set_axis_on()
            ax.set_title(title, loc="left", weight="bold", fontsize=12, color="#163047", pad=27)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e3eaf1")
            ax.tick_params(length=0, pad=6, colors="#42576b")
            # 에포크가 많아져도 숫자가 겹치지 않게 눈금 수를 제한한다.
            ax.set_xticks(np.linspace(x[0], x[-1], min(len(x), 8)).round())
            ax.set_xlim(0.5, x[-1] + 0.5)
            ax.set_xlabel("Epoch", color="#42576b")
            percent = idx in (1, 2)
            if percent:
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            for color, (name, y) in zip(COLORS, lines, strict=False):
                label = f"{name} {y[-1]:.2%}" if percent else f"{name} {y[-1]:.3f}"
                if idx == 3:
                    ax.bar(x, y, color="#4165ab", width=0.64, label=label)
                else:
                    ax.plot(x, y, color=color, label=label, marker="o", ms=3.5, lw=1.8)
                # 범례의 숫자는 마지막 값이고 점은 각 곡선의 최고값이다.
                # mAP50의 최고점과 best.pt를 고르는 mAP50–95의 최고점은 서로 다른 에포크일 수 있다.
                if idx == 1:
                    point = int(np.argmax(y))
                    ax.scatter(x[point], y[point], color=color, s=68, edgecolor="white", zorder=3)
            ax.legend(
                loc="lower left",
                bbox_to_anchor=(0, 1),
                ncol=3,
                fontsize=9,
                frameon=False,
                borderaxespad=0,
                handlelength=1.5,
                columnspacing=1.2,
            )
        self.figure.savefig(self.path, dpi=150)
        if self.root is not None:
            self.figure.canvas.draw_idle()
