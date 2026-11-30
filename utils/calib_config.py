# -*- coding: utf-8 -*-
"""YAML 配置加载与 CLI 覆盖（输出/编排侧公共工具，低耦合）。"""

import argparse
from pathlib import Path
from typing import Dict

import yaml


def load_yaml(path) -> Dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"配置文件不存在: {p}")
    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"配置文件顶层应为字典: {p}")
    return cfg


def merge_sections(cfg: Dict, *sections: str) -> Dict:
    """按给定顺序合并 YAML 中的若干 section（后者覆盖前者同名键）。"""
    out = {}
    for s in sections:
        out.update(cfg.get(s, {}) or {})
    return out


def apply_cli(merged: Dict, namespace: argparse.Namespace) -> Dict:
    """只把 CLI 显式给出的参数覆盖到配置（配合 argparse.SUPPRESS 使用）。"""
    result = dict(merged)
    for k, v in vars(namespace).items():
        if v is not argparse.SUPPRESS and k != "config":
            result[k] = v
    return result


def add_suppress(parser: argparse.ArgumentParser, *args, **kwargs) -> None:
    """添加默认值为 SUPPRESS 的参数，便于区分“未传”与“传了默认值”。"""
    kwargs.setdefault("default", argparse.SUPPRESS)
    parser.add_argument(*args, **kwargs)


def resolve_path(value, base) -> Path:
    """配置里的相对路径统一相对项目根目录（yololite 的父目录）解析。"""
    if value is None:
        return None
    p = Path(value)
    return p if p.is_absolute() else Path(base) / p
