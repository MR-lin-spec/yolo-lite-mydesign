# -*- coding: utf-8 -*-
"""标定训练日志（utils 层，输出侧）。

同时写入终端与 <run_dir>/train.log，并按 step 追加 <run_dir>/results.csv。
"""

import csv
import logging
import sys
from pathlib import Path


class CalibLogger:
    """双端日志器：终端 + .log 文件，附 CSV 指标记录。"""

    def __init__(self, run_dir: Path, log_name: str = "train.log",
                 csv_name: str = "results.csv") -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.run_dir / log_name
        self.csv_path = self.run_dir / csv_name
        self._csv_header = None

        self.logger = logging.getLogger(f"rc_calib_{id(self)}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s",
                                datefmt="%Y-%m-%d %H:%M:%S")
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        fh = logging.FileHandler(self.log_path, mode="w", encoding="utf-8")
        fh.setFormatter(fmt)
        self.logger.addHandler(sh)
        self.logger.addHandler(fh)
        self._handlers = (sh, fh)

    def info(self, msg: str) -> None:
        self.logger.info(msg)

    def warning(self, msg: str) -> None:
        self.logger.warning(msg)

    def error(self, msg: str) -> None:
        self.logger.error(msg)

    def metric(self, epoch: int, **values) -> None:
        """写一行 epoch 级 CSV，并同步打印到终端与日志文件。"""
        row = {"epoch": epoch}
        row.update({
            k: (round(float(v), 6) if isinstance(v, float) else v)
            for k, v in values.items()
        })
        if self._csv_header is None:
            self._csv_header = list(row.keys())
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=self._csv_header).writeheader()
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self._csv_header).writerow(row)
        text = " | ".join(f"{k}={v}" for k, v in row.items())
        self.logger.info(text)

    def close(self) -> None:
        for h in self._handlers:
            h.flush()
            h.close()
            self.logger.removeHandler(h)


def write_summary(metrics: dict, run_dir: Path) -> Path:
    """把可视化指标写成可直接查看的 summary.txt。"""
    run_dir = Path(run_dir)
    path = run_dir / "summary.txt"
    lines = ["RC-AutoCalib training summary", "=" * 32]
    for k, v in metrics.items():
        if isinstance(v, float):
            lines.append(f"{k:<32}: {v:.4f}")
        else:
            lines.append(f"{k:<32}: {v}")
    lines.append("")
    lines.append("Detailed images: vis/")
    lines.append("Per-step metrics: results.csv")
    lines.append("Training log: train.log")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
