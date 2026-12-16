# YOLO-Lite 🚀

import gc
import math
import random
import time
import warnings
from copy import copy, deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim

from yololite.data import build_dataloader, build_yolo_dataset
from yololite.engine.validator import DetectionValidator
from yololite.nn.tasks import DetectionModel
from yololite.utils.plotting import plot_images, plot_labels, plot_results
from yololite.cfg import get_cfg, get_save_dir
from yololite.data.utils import check_det_dataset
from yololite.nn.tasks import attempt_load_one_weight, attempt_load_weights
from yololite.utils import (
    DEFAULT_CFG,
    FILE_LOGGER,
    LOGGER,
    TQDM,
    colorstr,
    format_duration,
    set_logfile,
    yaml_save,
)
from yololite.utils.checks import check_imgsz, print_args
from yololite.utils.files import get_latest_run
from yololite.utils.torch_utils import (
    TORCH_2_4,
    de_parallel,
    EarlyStopping,
    ModelEMA,
    autocast,
    convert_optimizer_state_dict_to_fp16,
    init_seeds,
    one_cycle,
    select_device,
    strip_optimizer,
)


class DetectionTrainer:
    """
    单一检测训练器，负责配置、数据加载、优化器构建、训练循环、验证、检查点保存与最终评估。

    属性：
        args (SimpleNamespace): 训练器配置参数。
        validator (DetectionValidator): 验证器实例。
        model (nn.Module): 模型实例。
        save_dir (Path): 结果保存目录。
        wdir (Path): 权重保存目录。
        last (Path): 最近检查点路径。
        best (Path): 最佳检查点路径。
        save_period (int): 每 x 个 epoch 保存一次检查点（<1 禁用）。
        batch_size (int): 训练批量大小。
        epochs (int): 总 epoch 数。
        start_epoch (int): 起始 epoch。
        device (torch.device): 训练设备。
        amp (bool): 是否启用自动混合精度。
        scaler (amp.GradScaler): AMP 梯度缩放器。
        data (dict): 数据集字典。
        trainset (str): 训练集路径。
        testset (str): 验证/测试集路径。
        ema (ModelEMA): 模型指数移动平均。
        resume (bool): 是否从检查点恢复。
        lf (Callable): 学习率调度函数。
        optimizer (torch.optim.Optimizer): 优化器。
        scheduler (torch.optim.lr_scheduler._LRScheduler): 学习率调度器。
        best_fitness (float): 最佳适应度。
        fitness (float): 当前适应度。
        loss (torch.Tensor): 当前损失。
        tloss (torch.Tensor): 平均损失。
        loss_names (tuple): 损失名称。
        csv (Path): 结果 CSV 路径。
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides=None):
        """
        参数：
            cfg (str, optional): 配置文件路径。默认为 DEFAULT_CFG。
            overrides (dict, optional): 配置覆盖项。默认为 None。
        """
        self.args = get_cfg(cfg, overrides)  # 加载配置
        self.check_resume(overrides)  # 检查是否需要恢复训练
        self.device = select_device(self.args.device, self.args.batch)  # 选择设备
        self.validator = None  # 验证器
        self.metrics = None  # 评估指标
        self.plots = {}  # 绘图注册
        init_seeds(self.args.seed + 1, deterministic=self.args.deterministic)  # 初始化随机种子

        # 目录初始化
        self.save_dir = get_save_dir(self.args)  # 保存目录
        self.args.name = self.save_dir.name  # 更新名称
        self.wdir = self.save_dir / "weights"  # 权重目录
        self.wdir.mkdir(parents=True, exist_ok=True)  # 创建目录
        self.args.save_dir = str(self.save_dir)  # 保存目录字符串
        yaml_save(self.save_dir / "args.yaml", vars(self.args))  # 保存运行参数
        self.train_log_path = self.save_dir / "training.log"
        self.train_log_handler = set_logfile(self.train_log_path)
        self.last, self.best = self.wdir / "last.pt", self.wdir / "best.pt"  # 检查点路径
        self.save_period = self.args.save_period  # 保存周期

        # 训练参数
        self.batch_size = self.args.batch  # 批量大小
        self.epochs = self.args.epochs or 100  # 总 epoch 数
        self.start_epoch = 0  # 起始 epoch
        print_args(vars(self.args))  # 打印参数

        # 设备设置
        if self.device.type in {"cpu", "mps"}:
            self.args.workers = 0  # CPU 时工作线程为 0

        # 模型和数据集
        self.model = self.args.model  # 模型路径或实例
        self.trainset, self.testset = self.get_dataset()  # 获取数据集
        self.ema = None  # EMA

        # 优化工具
        self.lf = None  # 学习率调度函数
        self.optimizer = None  # 优化器
        self.scheduler = None  # 调度器

        # epoch 级指标
        self.best_fitness = None
        self.fitness = None
        self.loss = None
        self.tloss = None
        self.loss_names = ["Loss"]
        self.csv = self.save_dir / "results.csv"  # 结果 CSV
        self.plot_idx = [0, 1, 2]  # 绘图索引

    # ------------------------------------------------------------------ #
    # 训练主流程
    # ------------------------------------------------------------------ #
    def train(self):
        """执行完整训练流程：设置、训练循环、验证、保存、最终评估。"""
        self._setup_train()  # 设置训练

        nb = len(self.train_loader)  # 批次数
        nw = max(round(self.args.warmup_epochs * nb), 100) if self.args.warmup_epochs > 0 else -1  # 热身迭代
        last_opt_step = -1  # 最后优化步
        self.epoch_time = 0
        self.epoch_time_start = time.time()
        self.train_time_start = time.time()

        LOGGER.info(
            f"图像大小 {self.args.imgsz} 训练, {self.args.imgsz} 验证\n"
            f"将结果记录到 {colorstr('bold', self.save_dir)}\n"
            f"开始训练 " + (f"{self.args.time} 小时..." if self.args.time else f"{self.epochs} 个周期...")
        )
        if self.args.close_mosaic:
            base_idx = (self.epochs - self.args.close_mosaic) * nb
            self.plot_idx.extend([base_idx, base_idx + 1, base_idx + 2])

        epoch = self.start_epoch
        self.optimizer.zero_grad()

        while True:
            self.epoch = epoch
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.scheduler.step()  # 更新学习率

            self._model_train()  # 设置模型训练模式
            LOGGER.info(self.progress_string())  # 终端与 .log 均记录表头
            pbar = TQDM(enumerate(self.train_loader), total=nb)  # 进度条

            # 关闭马赛克增强
            if epoch == (self.epochs - self.args.close_mosaic):
                self._close_dataloader_mosaic()
                self.train_loader.reset()

            self.tloss = None
            for i, batch in pbar:
                # 热身
                ni = i + nb * epoch
                if ni <= nw:
                    xi = [0, nw]
                    self.accumulate = max(
                        1, int(np.interp(ni, xi, [1, self.args.nbs / self.batch_size]).round())
                    )
                    for j, x in enumerate(self.optimizer.param_groups):
                        x["lr"] = np.interp(
                            ni,
                            xi,
                            [self.args.warmup_bias_lr if j == 0 else 0.0, x["initial_lr"] * self.lf(epoch)],
                        )
                        if "momentum" in x:
                            x["momentum"] = np.interp(
                                ni, xi, [self.args.warmup_momentum, self.args.momentum]
                            )

                # 前向
                with autocast(self.amp):
                    batch = self.preprocess_batch(batch)
                    self.loss, self.loss_items = self.model(batch)
                    self.tloss = (
                        (self.tloss * i + self.loss_items) / (i + 1)
                        if self.tloss is not None
                        else self.loss_items
                    )

                # 反向
                if not self.loss.dim() == 0:
                    self.loss = self.loss.sum()
                self.scaler.scale(self.loss).backward()

                # 优化步
                if ni - last_opt_step >= self.accumulate:
                    self.optimizer_step()
                    last_opt_step = ni
                    if self.args.time:
                        self.stop = (time.time() - self.train_time_start) > (self.args.time * 3600)
                        if self.stop:
                            break

                # 日志：进度条仍只在终端显示，相同内容写入 .log 避免刷屏
                loss_length = self.tloss.shape[0] if len(self.tloss.shape) else 1
                progress = ("%11s" * 2 + "%11.4g" * (2 + loss_length)) % (
                    f"{epoch + 1}/{self.epochs}",
                    f"{self._get_memory():.3g}G",
                    *(self.tloss if loss_length > 1 else torch.unsqueeze(self.tloss, 0)),
                    batch["cls"].shape[0],
                    batch["img"].shape[-1],
                )
                pbar.set_description(progress)
                FILE_LOGGER.info(progress)
                if self.args.plots and ni in self.plot_idx:
                    self.plot_training_samples(batch, ni)

            # 学习率记录
            self.lr = {f"lr/pg{ir}": x["lr"] for ir, x in enumerate(self.optimizer.param_groups)}
            final_epoch = epoch + 1 >= self.epochs
            self.ema.update_attr(self.model, include=["yaml", "nc", "args", "names", "stride", "class_weights"])

            # 验证
            if self.args.val or final_epoch or self.stopper.possible_stop or self.stop:
                self.metrics, self.fitness = self.validate()

            self.save_metrics(metrics={**self.label_loss_items(self.tloss), **self.metrics, **self.lr})
            self.stop |= self.stopper(epoch + 1, self.fitness) or final_epoch
            if self.args.time:
                self.stop |= (time.time() - self.train_time_start) > (self.args.time * 3600)

            # 保存模型
            if self.args.save or final_epoch:
                self.save_model()

            # 时间调度
            t = time.time()
            self.epoch_time = t - self.epoch_time_start
            self.epoch_time_start = t
            if self.args.time:
                mean_epoch_time = (t - self.train_time_start) / (epoch - self.start_epoch + 1)
                self.epochs = self.args.epochs = math.ceil(self.args.time * 3600 / mean_epoch_time)
                self._setup_scheduler()
                self.scheduler.last_epoch = self.epoch
                self.stop |= epoch >= self.epochs

            self._clear_memory()

            if self.stop:
                break
            epoch += 1

        # 最终评估
        self.final_eval()
        if self.args.plots:
            self.plot_metrics()
        self._clear_memory()

        seconds = time.time() - self.train_time_start
        LOGGER.info(
            f"\n{epoch - self.start_epoch + 1} 个周期完成，"
            f"训练总耗时 {format_duration(seconds)}（{seconds / 3600:.3f} 小时）。"
        )

    # ------------------------------------------------------------------ #
    # 训练设置
    # ------------------------------------------------------------------ #
    def _setup_train(self):
        """构建模型、数据加载器、优化器、EMA、调度器、验证器与早停。"""
        ckpt = self.setup_model()  # 加载/创建模型
        self.model = self.model.to(self.device)
        self.set_model_attributes()

        # 冻结层
        freeze_list = (
            self.args.freeze
            if isinstance(self.args.freeze, list)
            else range(self.args.freeze)
            if isinstance(self.args.freeze, int)
            else []
        )
        always_freeze_names = [".dfl"]
        self.freeze_layer_names = [f"model.{x}." for x in freeze_list] + always_freeze_names
        for k, v in self.model.named_parameters():
            if any(x in k for x in self.freeze_layer_names):
                LOGGER.info(f"冻结层 '{k}'")
                v.requires_grad = False
            elif not v.requires_grad and v.dtype.is_floating_point:
                LOGGER.warning(f"设置 'requires_grad=True' 为冻结层 '{k}'")
                v.requires_grad = True

        # AMP
        self.amp = torch.tensor(self.args.amp).to(self.device)
        if self.amp:
            self.model = self.model.to(self.device)
        self.amp = bool(self.amp)
        self.scaler = (
            torch.amp.GradScaler("cuda", enabled=self.amp)
            if TORCH_2_4
            else torch.cuda.amp.GradScaler(enabled=self.amp)
        )

        # 图像大小
        gs = max(int(self.model.stride.max() if hasattr(self.model, "stride") else 32), 32)
        self.args.imgsz = check_imgsz(self.args.imgsz, stride=gs, floor=gs, max_dim=1)
        self.stride = gs

        # 数据加载器
        self.train_loader = self.get_dataloader(self.trainset, batch_size=self.batch_size, mode="train")
        self.test_loader = self.get_dataloader(self.testset, batch_size=self.batch_size * 2, mode="val")

        # 验证器与指标
        self.validator = self.get_validator()
        metric_keys = self.validator.metrics.keys + self.label_loss_items(prefix="val")
        self.metrics = dict(zip(metric_keys, [0] * len(metric_keys)))

        # EMA
        self.ema = ModelEMA(self.model)
        if self.args.plots:
            self.plot_training_labels()

        # 优化器
        self.accumulate = max(round(self.args.nbs / self.batch_size), 1)
        weight_decay = self.args.weight_decay * self.batch_size * self.accumulate / self.args.nbs
        iterations = (
            math.ceil(len(self.train_loader.dataset) / max(self.batch_size, self.args.nbs)) * self.epochs
        )
        self.optimizer = self.build_optimizer(
            model=self.model,
            name=self.args.optimizer,
            lr=self.args.lr0,
            momentum=self.args.momentum,
            decay=weight_decay,
            iterations=iterations,
        )

        self._setup_scheduler()

        # 早停与恢复
        self.stopper, self.stop = EarlyStopping(patience=self.args.patience), False
        self.resume_training(ckpt)
        self.scheduler.last_epoch = self.start_epoch - 1

    def _setup_scheduler(self):
        """初始化学习率调度器。"""
        if self.args.cos_lr:
            self.lf = one_cycle(1, self.args.lrf, self.epochs)
        else:
            self.lf = lambda x: max(1 - x / self.epochs, 0) * (1.0 - self.args.lrf) + self.args.lrf
        self.scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=self.lf)

    def _model_train(self):
        """设置模型为训练模式，冻结 BN 统计。"""
        self.model.train()
        freeze_layer_names = getattr(self, "freeze_layer_names", [])
        for n, m in self.model.named_modules():
            if any(f in n for f in freeze_layer_names) and isinstance(m, nn.BatchNorm2d):
                m.eval()

    def optimizer_step(self):
        """执行一次优化步：梯度裁剪、缩放器 step、清零梯度、更新 EMA。"""
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()
        if self.ema:
            self.ema.update(self.model)

    # ------------------------------------------------------------------ #
    # 数据 / 模型 / 验证器
    # ------------------------------------------------------------------ #
    def get_dataset(self):
        """检查并获取数据集，返回 (训练集路径, 验证/测试集路径)。"""
        data = check_det_dataset(self.args.data)
        if "yaml_file" in data:
            self.args.data = data["yaml_file"]
        self.data = data
        return data["train"], data.get("val") or data.get("test")

    def setup_model(self):
        """加载/创建/下载模型，返回检查点（用于恢复）。"""
        if isinstance(self.model, torch.nn.Module):
            return None

        cfg, weights = self.model, None
        ckpt = None
        if str(self.model).endswith(".pt"):
            weights, ckpt = attempt_load_one_weight(self.model)
            cfg = weights.yaml
        elif isinstance(self.args.pretrained, (str, Path)):
            weights, _ = attempt_load_one_weight(self.args.pretrained)
        self.model = self.get_model(cfg=cfg, weights=weights, verbose=True)
        return ckpt

    def get_model(self, cfg=None, weights=None, verbose=True):
        """创建并返回检测模型。"""
        model = DetectionModel(cfg, nc=self.data["nc"], verbose=verbose)
        if weights:
            model.load(weights)
        return model

    def get_validator(self):
        """返回检测验证器。"""
        self.loss_names = "box_loss", "cls_loss", "dfl_loss"
        return DetectionValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args))

    def set_model_attributes(self):
        """设置模型属性：类别数、类别名、超参数。"""
        self.model.nc = self.data["nc"]
        self.model.names = self.data["names"]
        self.model.args = self.args

    def get_dataloader(self, dataset_path, batch_size=16, mode="train"):
        """构建数据加载器。"""
        assert mode in {"train", "val"}, f"模式必须为 'train' 或 'val'，而不是 {mode}。"
        dataset = self.build_dataset(dataset_path, mode, batch_size)
        shuffle = mode == "train"
        if getattr(dataset, "rect", False) and shuffle:
            LOGGER.warning("'rect=True' 与 DataLoader 打乱不兼容，设置 shuffle=False")
            shuffle = False
        workers = self.args.workers if mode == "train" else self.args.workers * 2
        return build_dataloader(dataset, batch_size, workers, shuffle)

    def build_dataset(self, img_path, mode="train", batch=None):
        """构建 YOLO 数据集。"""
        gs = max(int(de_parallel(self.model).stride.max() if self.model else 0), 32)
        return build_yolo_dataset(
            self.args, img_path, batch, self.data, mode=mode, rect=mode == "val", stride=gs
        )

    def preprocess_batch(self, batch):
        """预处理批次：归一化与多尺度。"""
        batch["img"] = batch["img"].to(self.device, non_blocking=True).float() / 255
        if self.args.multi_scale:
            imgs = batch["img"]
            sz = (
                random.randrange(int(self.args.imgsz * 0.5), int(self.args.imgsz * 1.5 + self.stride))
                // self.stride
                * self.stride
            )
            sf = sz / max(imgs.shape[2:])
            if sf != 1:
                ns = [math.ceil(x * sf / self.stride) * self.stride for x in imgs.shape[2:]]
                imgs = nn.functional.interpolate(imgs, size=ns, mode="bilinear", align_corners=False)
            batch["img"] = imgs
        return batch

    # ------------------------------------------------------------------ #
    # 验证 / 指标 / 保存
    # ------------------------------------------------------------------ #
    def validate(self):
        """运行验证并返回 (指标, 适应度)。"""
        metrics = self.validator(self)
        fitness = metrics.pop("fitness", -self.loss.detach().cpu().numpy())
        if not self.best_fitness or self.best_fitness < fitness:
            self.best_fitness = fitness
        return metrics, fitness

    def label_loss_items(self, loss_items=None, prefix="train"):
        """返回带前缀的损失字典，或损失名称列表。"""
        keys = [f"{prefix}/{x}" for x in self.loss_names]
        if loss_items is not None:
            loss_items = [round(float(x), 5) for x in loss_items]
            return dict(zip(keys, loss_items))
        return keys

    def progress_string(self):
        """返回格式化进度字符串。"""
        return ("\n" + "%11s" * (4 + len(self.loss_names))) % (
            "Epoch",
            "GPU_mem",
            *self.loss_names,
            "Instances",
            "Size",
        )

    def save_metrics(self, metrics):
        """将指标追加写入 results.csv。"""
        keys, vals = list(metrics.keys()), list(metrics.values())
        n = len(metrics) + 2
        s = "" if self.csv.exists() else (("%s," * n % tuple(["epoch", "time"] + keys)).rstrip(",") + "\n")
        t = time.time() - self.train_time_start
        with open(self.csv, "a") as f:
            f.write(s + ("%.6g," * n % tuple([self.epoch + 1, t] + vals)).rstrip(",") + "\n")

    def save_model(self):
        """保存 last.pt / best.pt / epochN.pt。"""
        import io

        buffer = io.BytesIO()
        torch.save(
            {
                "epoch": self.epoch,
                "best_fitness": self.best_fitness,
                "model": None,
                "ema": deepcopy(self.ema.ema).half(),
                "updates": self.ema.updates,
                "optimizer": convert_optimizer_state_dict_to_fp16(deepcopy(self.optimizer.state_dict())),
                "train_args": vars(self.args),
                "train_metrics": {**self.metrics, **{"fitness": self.fitness}},
                "train_results": self.read_results_csv(),
                "date": datetime.now().isoformat(),
            },
            buffer,
        )
        serialized_ckpt = buffer.getvalue()

        self.last.write_bytes(serialized_ckpt)
        if self.best_fitness == self.fitness:
            self.best.write_bytes(serialized_ckpt)
        if (self.save_period > 0) and (self.epoch % self.save_period == 0):
            (self.wdir / f"epoch{self.epoch}.pt").write_bytes(serialized_ckpt)

    def read_results_csv(self):
        """读取 results.csv 为字典。"""
        import pandas as pd

        return pd.read_csv(self.csv).to_dict(orient="list") if self.csv.exists() else {}

    def final_eval(self):
        """对 best.pt 做最终评估，剥离优化器状态。"""
        ckpt = {}
        for f in self.last, self.best:
            if f.exists():
                if f is self.last:
                    ckpt = strip_optimizer(f)
                elif f is self.best:
                    k = "train_results"
                    strip_optimizer(f, updates={k: ckpt[k]} if k in ckpt else None)
                    LOGGER.info(f"\n验证 {f}...")
                    self.validator.args.plots = self.args.plots
                    self.metrics = self.validator(model=f)
                    self.metrics.pop("fitness", None)

    # ------------------------------------------------------------------ #
    # 恢复 / 马赛克 / 内存 / 绘图
    # ------------------------------------------------------------------ #
    def check_resume(self, overrides):
        """检查是否存在恢复检查点并更新参数。"""
        resume = self.args.resume
        if resume:
            try:
                exists = isinstance(resume, (str, Path)) and Path(resume).exists()
                last = Path(resume if exists else get_latest_run())
                ckpt_args = attempt_load_weights(last).args
                if not Path(ckpt_args["data"]).exists():
                    ckpt_args["data"] = self.args.data
                resume = True
                self.args = get_cfg(ckpt_args)
                self.args.model = self.args.resume = str(last)
                for k in ("imgsz", "batch", "device", "close_mosaic"):
                    if overrides and k in overrides:
                        setattr(self.args, k, overrides[k])
            except Exception as e:
                raise FileNotFoundError("恢复检查点未找到。") from e
        self.resume = resume

    def resume_training(self, ckpt):
        """从检查点恢复训练状态。"""
        if ckpt is None or not self.resume:
            return
        best_fitness = 0.0
        start_epoch = ckpt.get("epoch", -1) + 1
        if ckpt.get("optimizer", None) is not None:
            self.optimizer.load_state_dict(ckpt["optimizer"])
            best_fitness = ckpt["best_fitness"]
        if self.ema and ckpt.get("ema"):
            self.ema.ema.load_state_dict(ckpt["ema"].float().state_dict())
            self.ema.updates = ckpt["updates"]
        assert start_epoch > 0, (
            f"{self.args.model} 训练到 {self.epochs} 个周期已完成，无需恢复。\n"
            f"开始新训练，而不是恢复，i.e. 'yolo train model={self.args.model}'"
        )
        LOGGER.info(f"恢复训练 {self.args.model} 从第 {start_epoch + 1} 个周期到总共 {self.epochs} 个周期")
        if self.epochs < start_epoch:
            LOGGER.info(f"{self.model} 已训练 {ckpt['epoch']} 个周期。微调 {self.epochs} 个周期。")
            self.epochs += ckpt["epoch"]
        self.best_fitness = best_fitness
        self.start_epoch = start_epoch
        if start_epoch > (self.epochs - self.args.close_mosaic):
            self._close_dataloader_mosaic()

    def _close_dataloader_mosaic(self):
        """关闭马赛克增强。"""
        if hasattr(self.train_loader.dataset, "mosaic"):
            self.train_loader.dataset.mosaic = False
        if hasattr(self.train_loader.dataset, "close_mosaic"):
            LOGGER.info("关闭数据加载器马赛克")
            self.train_loader.dataset.close_mosaic(hyp=copy(self.args))

    def _get_memory(self):
        """返回加速器内存占用（GB）。"""
        if self.device.type == "mps":
            memory = torch.mps.driver_allocated_memory()
        elif self.device.type == "cpu":
            memory = 0
        else:
            memory = torch.cuda.memory_reserved()
        return memory / 1e9

    def _clear_memory(self):
        """清理加速器内存。"""
        gc.collect()
        if self.device.type == "mps":
            torch.mps.empty_cache()
        elif self.device.type == "cpu":
            return
        else:
            torch.cuda.empty_cache()

    def plot_training_samples(self, batch, ni):
        """绘制训练样本。"""
        plot_images(
            images=batch["img"],
            batch_idx=batch["batch_idx"],
            cls=batch["cls"].squeeze(-1),
            bboxes=batch["bboxes"],
            paths=batch["im_file"],
            fname=self.save_dir / f"train_batch{ni}.jpg",
            on_plot=self.on_plot,
        )

    def plot_metrics(self):
        """绘制 results.csv 指标图。"""
        plot_results(file=self.csv, on_plot=self.on_plot)

    def plot_training_labels(self):
        """绘制训练标签分布。"""
        boxes = np.concatenate([lb["bboxes"] for lb in self.train_loader.dataset.labels], 0)
        cls = np.concatenate([lb["cls"] for lb in self.train_loader.dataset.labels], 0)
        plot_labels(boxes, cls.squeeze(), names=self.data["names"], save_dir=self.save_dir, on_plot=self.on_plot)

    def on_plot(self, name, data=None):
        """注册绘图供回调使用。"""
        path = Path(name)
        self.plots[path] = {"data": data, "timestamp": time.time()}

    # ------------------------------------------------------------------ #
    # 优化器
    # ------------------------------------------------------------------ #
    def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        """
        构建优化器。

        参数：
            model (torch.nn.Module): 目标模型。
            name (str): 优化器名称，'auto' 时根据迭代次数自动选择。
            lr (float): 学习率。
            momentum (float): 动量。
            decay (float): 权重衰减。
            iterations (float): 迭代次数，用于 'auto' 选择。

        返回：
            torch.optim.Optimizer
        """
        g = [], [], []  # 参数组：权重(衰减)、归一化(不衰减)、偏置(不衰减)
        bn = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)
        if name == "auto":
            LOGGER.info(
                f"{colorstr('optimizer:')} 'optimizer=auto' 被找到，"
                f"忽略 'lr0={self.args.lr0}' 和 'momentum={self.args.momentum}'，"
                f"自动确定最佳 'optimizer'、'lr0' 和 'momentum'... "
            )
            nc = getattr(model, "nc", 10)
            lr_fit = round(0.002 * 5 / (4 + nc), 6)
            name, lr, momentum = ("SGD", 0.01, 0.9) if iterations > 10000 else ("AdamW", lr_fit, 0.9)
            self.args.warmup_bias_lr = 0.0

        for module_name, module in model.named_modules():
            for param_name, param in module.named_parameters(recurse=False):
                fullname = f"{module_name}.{param_name}" if module_name else param_name
                if "bias" in fullname:
                    g[2].append(param)
                elif isinstance(module, bn):
                    g[1].append(param)
                else:
                    g[0].append(param)

        optimizers = {"Adam", "Adamax", "AdamW", "NAdam", "RAdam", "RMSProp", "SGD", "auto"}
        name = {x.lower(): x for x in optimizers}.get(name.lower())
        if name in {"Adam", "Adamax", "AdamW", "NAdam", "RAdam"}:
            optimizer = getattr(optim, name, optim.Adam)(
                g[2], lr=lr, betas=(momentum, 0.999), weight_decay=0.0
            )
        elif name == "RMSProp":
            optimizer = optim.RMSprop(g[2], lr=lr, momentum=momentum)
        elif name == "SGD":
            optimizer = optim.SGD(g[2], lr=lr, momentum=momentum, nesterov=True)
        else:
            raise NotImplementedError(f"优化器 '{name}' 未找到。")

        optimizer.add_param_group({"params": g[0], "weight_decay": decay})
        optimizer.add_param_group({"params": g[1], "weight_decay": 0.0})
        LOGGER.info(
            f"{colorstr('optimizer:')} {type(optimizer).__name__}(lr={lr}, momentum={momentum}) 带参数组 "
            f"{len(g[1])} 权重(衰减=0.0)，{len(g[0])} 权重(衰减={decay})，{len(g[2])} 偏置(衰减=0.0)"
        )
        return optimizer