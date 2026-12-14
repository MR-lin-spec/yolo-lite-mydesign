"""批量计算 COCO 小目标指标（APs / APm / APl + 分类别 mAP）并生成分析报告.md。

指标计算完全使用官方 pycocotools.cocoeval.COCOeval：
    gt = COCO(gt_coco.json)
    dt = gt.loadRes(predictions_<model>.json)
    ev = COCOeval(gt, dt, 'bbox'); ev.evaluate(); ev.accumulate(); ev.summarize()
    - 总体指标：ev.stats[3]=AP_small, [4]=AP_medium, [5]=AP_large
    - 分类别指标：ev.eval['precision'] / ev.eval['recall']（官方数组，形状 [T,R,K,A,M]）
      每类 AP = precision[:,:,k,area=0,maxdet=2] 去掉 -1 后取均值（COCO 官方口径）

脚本只负责：批量发现 JSON、调用官方 COCOeval、提取官方指标、写 Markdown 报告。

用法：
    python calc_smallobj.py
    python calc_smallobj.py --input smallobj_eval_output
    python calc_smallobj.py --input smallobj_eval_output --report 分析报告.md --only train-ours train_carafe

依赖：pycocotools（pip install pycocotools）。若 yolomaster 环境未安装，
     可用已安装的环境运行，例如：
     /home/yf/miniconda3/envs/pytorch_YOLO_RT/bin/python calc_smallobj.py
"""

import argparse
import contextlib
import glob
import io
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

# pycocotools 在部分环境未安装，给出友好提示
try:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
except ImportError as e:
    raise SystemExit(
        '缺少 pycocotools。请先安装：pip install pycocotools\n'
        '或使用已安装的环境运行，例如：\n'
        '  /home/yf/miniconda3/envs/pytorch_YOLO_RT/bin/python calc_smallobj.py\n'
        f'原始错误: {e}'
    )

DEFAULT_INPUT = Path(__file__).resolve().parent / 'smallobj_eval_output'

# COCO 面积定义与 eval 数组下标
AREA_SMALL, AREA_MEDIUM = 1024, 9216
A_ALL, A_SMALL, A_MEDIUM, A_LARGE = 0, 1, 2, 3   # areaRng 下标
M_ALL = 2                                          # maxDets=100 下标
IOU_50, IOU_75 = 0, 5                              # IoU=0.50 / 0.75 在 iouThrs 中的下标


def parse_opt():
    parser = argparse.ArgumentParser(
        description='批量计算 COCO 指标（mAPs/mAPm/mAPl + 分类别 mAP）并生成分析报告.md',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--input', '-i', type=str, default=str(DEFAULT_INPUT),
                        help='smallobj_eval_output 目录（含 gt_coco.json 与 predictions_*.json）')
    parser.add_argument('--gt', type=str, default=None, help='GT COCO JSON 路径（默认 <input>/gt_coco.json）')
    parser.add_argument('--report', type=str, default=None, help='报告输出路径（默认 <input>/分析报告.md）')
    parser.add_argument('--only', nargs='+', type=str, default=None, help='仅计算名称含这些字符串的模型')
    return parser.parse_args()


def discover_predictions(input_dir: str, only: Optional[List[str]] = None):
    files = sorted(glob.glob(os.path.join(input_dir, 'predictions_*.json')))
    if only:
        files = [f for f in files if any(k in os.path.basename(f) for k in only)]
    return files


def model_name_from_path(path: str) -> str:
    name = os.path.splitext(os.path.basename(path))[0]
    return name[len('predictions_'):] if name.startswith('predictions_') else name


def load_summary(input_dir: str) -> Dict[str, dict]:
    """读取 main_smallobjeval.py 生成的 summary.json，按模型名索引。"""
    path = os.path.join(input_dir, 'summary.json')
    if not os.path.isfile(path):
        return {}
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    return {m['model']: m for m in data.get('models', []) if 'model' in m}


def gt_statistics(gt_coco) -> dict:
    """统计 GT 的面积分布与每个类别的标注数。"""
    area = {'small': 0, 'medium': 0, 'large': 0}
    per_class = {cid: 0 for cid in gt_coco.getCatIds()}
    per_class_small = {cid: 0 for cid in gt_coco.getCatIds()}
    for ann in gt_coco.dataset['annotations']:
        a = ann.get('area', 0)
        if a < AREA_SMALL:
            area['small'] += 1
            per_class_small[ann['category_id']] = per_class_small.get(ann['category_id'], 0) + 1
        elif a < AREA_MEDIUM:
            area['medium'] += 1
        else:
            area['large'] += 1
        per_class[ann['category_id']] = per_class.get(ann['category_id'], 0) + 1
    names = {cid: gt_coco.cats[cid]['name'] for cid in gt_coco.getCatIds()}
    return {
        'num_images': len(gt_coco.getImgIds()),
        'area_dist': area,
        'cat_ids': list(gt_coco.getCatIds()),
        'cat_names': names,
        'cat_counts': per_class,
        'cat_small_counts': per_class_small,
    }


def _safe_mean(arr):
    """对官方 precision/recall 数组去掉 -1（无有效标注）后取均值。"""
    import numpy as np
    valid = arr[arr > -1]
    return float(valid.mean()) if valid.size else None


def evaluate_one(gt_coco, pred_path: str) -> dict:
    """用官方 COCOeval 评测单个模型，返回总体指标 + 分类别指标。"""
    coco_dt = gt_coco.loadRes(pred_path)
    ev = COCOeval(gt_coco, coco_dt, 'bbox')
    ev.evaluate()
    ev.accumulate()
    # 抑制 summarize 的 12 行打印（指标仍写入 ev.stats）
    with contextlib.redirect_stdout(io.StringIO()):
        ev.summarize()
    s = ev.stats
    overall = {
        'AP': float(s[0]), 'AP50': float(s[1]), 'AP75': float(s[2]),
        'APs': float(s[3]), 'APm': float(s[4]), 'APl': float(s[5]),
    }

    # 分类别：来自官方 eval 数组 precision[T,R,K,A,M] / recall[T,K,A,M]
    prec, rec = ev.eval['precision'], ev.eval['recall']
    per_class = {}
    for k, cid in enumerate(ev.params.catIds):
        name = gt_coco.cats[cid]['name']
        per_class[cid] = {
            'name': name,
            'AP': _safe_mean(prec[:, :, k, A_ALL, M_ALL]),
            'AP50': _safe_mean(prec[IOU_50, :, k, A_ALL, M_ALL]),
            'AP75': _safe_mean(prec[IOU_75, :, k, A_ALL, M_ALL]),
            'APs': _safe_mean(prec[:, :, k, A_SMALL, M_ALL]),
            'AR': _safe_mean(rec[:, k, A_ALL, M_ALL]),
        }
    return {'overall': overall, 'per_class': per_class}


def fmt(v, digits=4):
    return '—' if v is None else f'{v:.{digits}f}'


def build_report(rows: List[dict], gt_info: dict, input_dir: str) -> str:
    n_img = gt_info['num_images']
    dist = gt_info['area_dist']
    cat_ids = gt_info['cat_ids']
    cat_names = gt_info['cat_names']
    cat_counts = gt_info['cat_counts']
    cat_small_counts = gt_info['cat_small_counts']
    n_gt = dist['small'] + dist['medium'] + dist['large']
    ok_rows = [r for r in rows if 'coco' in r]

    lines: List[str] = []
    lines.append('# 小目标评测分析报告')
    lines.append('')
    lines.append(f'> 生成时间：{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}  ')
    lines.append(f'> 结果目录：`{input_dir}`  ')
    lines.append('> 指标来源：官方 `pycocotools.cocoeval.COCOeval`（bbox, IoU=0.50:0.95）；'
                 '分类别 mAP 取自官方 `COCOeval.eval["precision"]` 数组')
    lines.append('')
    lines.append('---')
    lines.append('')

    # 1. 概览
    lines.append('## 1. 评测概览')
    lines.append('')
    lines.append(f'- 验证集图片数：**{n_img}**')
    lines.append(f'- GT 标注总数：**{n_gt}**')
    lines.append(f'- 面积分布：小目标(&lt;32²) **{dist["small"]}**（{dist["small"]/n_gt*100:.1f}%）、'
                 f'中目标(32²~96²) **{dist["medium"]}**（{dist["medium"]/n_gt*100:.1f}%）、'
                 f'大目标(&gt;96²) **{dist["large"]}**（{dist["large"]/n_gt*100:.1f}%）')
    lines.append(f'- 参评模型数：**{len(rows)}**（成功 {len(ok_rows)}）')
    lines.append('- 类别及 GT 数量（小）：' + '、'.join(
        f'**{cat_names[cid]}** {cat_counts.get(cid, 0)} ({cat_small_counts.get(cid, 0)})'
        for cid in cat_ids))
    if dist['small'] < 50:
        lines.append(f'> ⚠️ 注意：小目标样本仅 {dist["small"]} 个，占比较低，APs 的统计置信度有限，'
                     '排序结果仅供参考。')
    lines.append('')

    # 2. 总体小目标指标（按 APs 排序）
    lines.append('## 2. 总体小目标指标对比（按 APs 降序）')
    lines.append('')
    lines.append('| 排名 | 模型 | APs (小) | APm (中) | APl (大) | AP (总体) | AP50 | AP75 | 官方 mAP50-95 |')
    lines.append('| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    ranked = sorted(ok_rows, key=lambda r: r['coco']['overall']['APs'], reverse=True)
    for i, r in enumerate(ranked, 1):
        c = r['coco']['overall']
        off = r.get('official', {}).get('official_metrics', {})
        mp = off.get('mAP50-95')
        if isinstance(mp, str):
            mp = None
        lines.append(
            f'| {i} | {r["model"]} | {fmt(c["APs"])} | {fmt(c["APm"])} | {fmt(c["APl"])} | '
            f'{fmt(c["AP"])} | {fmt(c["AP50"])} | {fmt(c["AP75"])} | {fmt(mp)} |'
        )
    lines.append('')

    # 3. 分类别 mAP 矩阵（每行一个模型，列为各类别 AP）
    lines.append('## 3. 分类别 mAP 对比（AP @ IoU=0.50:0.95，列=类别）')
    lines.append('')
    header = '| 模型 |' + ''.join(f' {cat_names[cid]} |' for cid in cat_ids) + ' 宏平均(mAP) |'
    lines.append(header)
    lines.append('| --- |' + '---: |' * (len(cat_ids) + 1))
    for r in ranked:
        pc = r['coco']['per_class']
        aps = [pc[cid]['AP'] for cid in cat_ids]
        valid = [v for v in aps if v is not None]
        macro = sum(valid) / len(valid) if valid else None
        lines.append(f'| {r["model"]} |' + ''.join(f' {fmt(pc[cid]["AP"])} |' for cid in cat_ids)
                     + f' {fmt(macro)} |')
    lines.append('')

    # 4. 各类别最佳模型
    lines.append('## 4. 各类别最佳模型')
    lines.append('')
    lines.append('| 类别 | 最佳模型 (AP) | AP | 该类 AP50 | 该类 APs | GT 数量 |')
    lines.append('| --- | --- | ---: | ---: | ---: | ---: |')
    for cid in cat_ids:
        valid = [r for r in ok_rows if r['coco']['per_class'][cid]['AP'] is not None]
        if not valid:
            lines.append(f'| {cat_names[cid]} | — | — | — | — | {cat_counts.get(cid,0)} |')
            continue
        b = max(valid, key=lambda r: r['coco']['per_class'][cid]['AP'])
        bc = b['coco']['per_class'][cid]
        lines.append(f'| {cat_names[cid]} | {b["model"]} | {fmt(bc["AP"])} | '
                     f'{fmt(bc["AP50"])} | {fmt(bc["APs"])} | {cat_counts.get(cid, 0)} |')
    lines.append('')

    # 5. 每个模型 × 每个类别的详细指标
    lines.append('## 5. 分类别详细指标（AP / AP50 / AP75 / APs / AR）')
    lines.append('')
    lines.append('| 模型 | 类别 | AP | AP50 | AP75 | APs | AR |')
    lines.append('| --- | --- | ---: | ---: | ---: | ---: | ---: |')
    for r in ranked:
        pc = r['coco']['per_class']
        for cid in cat_ids:
            m = pc[cid]
            lines.append(f'| {r["model"]} | {m["name"]} | {fmt(m["AP"])} | {fmt(m["AP50"])} | '
                         f'{fmt(m["AP75"])} | {fmt(m["APs"])} | {fmt(m["AR"])} |')
    lines.append('')
    lines.append('> 注：APs 为该类小目标（面积 &lt; 32²）的 AP；若该类在小目标面积段无 GT 标注则为 “—”'
                 '（概览中括号内数字为各类小目标 GT 数量）。')
    lines.append('')

    # 6. 总体各指标最佳
    lines.append('## 6. 总体各指标最佳模型')
    lines.append('')
    lines.append('| 指标 | 最佳模型 | 数值 |')
    lines.append('| --- | --- | ---: |')
    for key, label in [('APs', 'AP_small（小目标）'), ('APm', 'AP_medium（中目标）'),
                       ('APl', 'AP_large（大目标）'), ('AP', 'AP（总体）')]:
        if ok_rows:
            b = max(ok_rows, key=lambda r: r['coco']['overall'][key])
            lines.append(f'| {label} | {b["model"]} | {fmt(b["coco"]["overall"][key])} |')
    lines.append('')

    # 7. 官方 mAP50 / P / R 对照
    has_official = any(r.get('official', {}).get('official_metrics') for r in rows)
    if has_official:
        lines.append('## 7. 官方 mAP50 / P / R 对照')
        lines.append('')
        lines.append('| 模型 | 官方 mAP50 | 官方 mAP50-95 | Precision | Recall | 预测框数 |')
        lines.append('| --- | ---: | ---: | ---: | ---: | ---: |')
        for r in ranked:
            off = r.get('official', {}).get('official_metrics', {})
            def g(k):
                v = off.get(k)
                return fmt(v) if not isinstance(v, str) else '—'
            lines.append(
                f'| {r["model"]} | {g("mAP50")} | {g("mAP50-95")} | {g("precision")} | '
                f'{g("recall")} | {r.get("official", {}).get("num_predictions", "—")} |'
            )
        lines.append('')

    # 8. 失败的模型
    failed = [r for r in rows if 'coco' not in r]
    if failed:
        lines.append('## 8. 评测失败的模型')
        lines.append('')
        for r in failed:
            lines.append(f'- `{r["model"]}`：{r.get("error", "未知错误")}')
        lines.append('')

    lines.append('---')
    lines.append('')
    lines.append('## 指标说明')
    lines.append('')
    lines.append('- **APs / APm / APl**：COCO 标准下按目标面积划分的平均精度。'
                 'small = 面积 &lt; 32×32，medium = 32×32 ~ 96×96，large = &gt; 96×96。')
    lines.append('- **分类别 AP**：官方 `COCOeval.eval["precision"][:,:,k,0,2]`（IoU=0.50:0.95, area=all, '
                 'maxDets=100）去掉无效值后的均值，宏平均为各类别 AP 的算术平均。')
    lines.append('- 所有指标均由官方 `COCOeval` 在 bbox 任务下计算，与 Ultralytics `val()` 的 mAP50-95 '
                 '口径一致（后者不区分面积、不逐类别展示）。')
    lines.append('- 若某些模型 mAP 明显偏低或为 0，通常是其类别空间与数据集类别不一致所致，'
                 '详见 `summary.json` 中的 `official_metrics`。')
    lines.append('')
    return '\n'.join(lines)


def main():
    args = parse_opt()
    input_dir = os.path.abspath(args.input)
    gt_path = args.gt or os.path.join(input_dir, 'gt_coco.json')
    report_path = args.report or os.path.join(input_dir, '分析报告.md')

    if not os.path.isfile(gt_path):
        raise SystemExit(f'GT 文件不存在: {gt_path}')

    pred_files = discover_predictions(input_dir, args.only)
    if not pred_files:
        raise SystemExit(f'未找到 predictions_*.json: {input_dir}')

    print(f'GT        : {gt_path}')
    print(f'预测文件数: {len(pred_files)}')
    print(f'报告输出  : {report_path}\n')

    print('加载 GT 并建立索引...')
    gt_coco = COCO(gt_path)
    gt_info = gt_statistics(gt_coco)
    print(f'图片 {gt_info["num_images"]} 张, 面积分布 {gt_info["area_dist"]}\n')

    summary = load_summary(input_dir)
    rows: List[dict] = []
    for pf in pred_files:
        name = model_name_from_path(pf)
        print(f'评测: {name} ...')
        try:
            coco_metrics = evaluate_one(gt_coco, pf)
            o = coco_metrics['overall']
            rows.append({'model': name, 'coco': coco_metrics, 'official': summary.get(name, {})})
            print(f'  APs={fmt(o["APs"])} APm={fmt(o["APm"])} APl={fmt(o["APl"])}')
        except Exception as e:
            print(f'  [失败] {type(e).__name__}: {e}')
            rows.append({'model': name, 'error': f'{type(e).__name__}: {e}',
                         'official': summary.get(name, {})})

    report = build_report(rows, gt_info, input_dir)
    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)

    ok = sum(1 for r in rows if 'coco' in r)
    print(f'\n完成: 成功 {ok}/{len(rows)}')
    print(f'报告已生成: {report_path}')


if __name__ == '__main__':
    main()