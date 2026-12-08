#!/usr/bin/env python3
"""
One-click execution entry point for Dysformer training and supplementary mechanistic studies.

Note on `use_graph`:
    `use_graph` controls the optional auxiliary pairwise graph (GraphConv) branch.
    Core Dysformer defaults to `use_graph=0` (graph-free, topology reconstructed purely from node representations);
    `use_graph=1` is only enabled for reviewer-requested auxiliary pairwise-graph control/probe experiments.

Examples:
    # 1. Train Dysformer from a YAML benchmark configuration:
    python run_dysformer.py --config configs/cora.yaml --seed 42 --device 0

    # 2. Run any supplementary mechanistic experiment (Q1, Q3, Q4, Q5, Q6):
    python run_dysformer.py --experiment q1 --seed 42 --device 0
    python run_dysformer.py --experiment q3_removal --seed 42 --device 0
    python run_dysformer.py --experiment q3_hzero --seed 42 --device 0
    python run_dysformer.py --experiment q4 --device 0
    python run_dysformer.py --experiment q5 --seed 42 --device 0
    python run_dysformer.py --experiment q6 --seed 42 --device 0

    # 3. Run unit smoke & gradient verification test:
    python run_dysformer.py --experiment smoke
"""
import argparse
import os
import subprocess
import sys
from types import SimpleNamespace

import torch
import yaml

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if os.path.join(REPO_ROOT, "medium") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "medium"))


EXP_MAP = {
    "q1": "experiments/exp_q1_gromov_and_hierarchy.py",
    "q3_removal": "experiments/exp_q3_pubmed_composite_removal.py",
    "q3_hzero": "experiments/exp_q3_pubmed_hzero_recovery.py",
    "q4": "experiments/exp_q4_hyperedge_semantics_10seed.py",
    "q5": "experiments/exp_q5_cross_dataset_factorial.py",
    "q6": "experiments/exp_q6_arxiv_hdpc_gradients.py",
    "plot_figs": "experiments/plot_supplementary_figs.py",
    "smoke": "tests/test_smoke_and_gradients.py",
}


def run_from_yaml(cfg_path: str, seed_override=None, device_id: int = 0, data_dir=None):
    if data_dir:
        os.environ["DYSFORMER_DATA_DIR"] = os.path.abspath(data_dir)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # If it is a study config referencing one or more experiment scripts, dispatch directly
    if "script" in cfg or "scripts" in cfg:
        scripts = [cfg["script"]] if "script" in cfg else list(cfg["scripts"].values())
        for sc in scripts:
            cmd = [sys.executable, os.path.join(REPO_ROOT, sc)]
            if seed_override is not None and cfg.get("experiment") != "q4":
                cmd += ["--seed", str(seed_override)]
            cmd += ["--device", str(device_id)]
            print("Running:", " ".join(cmd))
            ret = subprocess.call(cmd)
            if ret != 0:
                raise SystemExit(ret)
        raise SystemExit(0)

    from dysformer_mech.data import load_benchmark_dataset
    from dysformer_mech.models import DysformerV2
    from dysformer_mech.trainer import train_node_classifier
    from dysformer_mech.utils import fix_seed

    seed = int(seed_override if seed_override is not None else cfg.get("seed", 42))
    fix_seed(seed)
    device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
    ds = load_benchmark_dataset(
        name=cfg["dataset"],
        split_mode=cfg.get("split_mode", "random"),
        seed=seed,
        feat_norm=bool(cfg.get("feat_norm", True)),
        train_prop=float(cfg.get("train_prop", 0.5)),
        valid_prop=float(cfg.get("valid_prop", 0.25)),
    )
    # use_graph: 可选辅助成对图分支开关（0 = 默认核心无图 Dysformer；1 = 审稿补充对照用的辅助成对图 GraphConv 分支）
    cfg.setdefault("use_graph", 0)
    cfg["seed"] = seed
    cfg["in_channels"] = ds.graph["node_feat"].size(1)
    cfg["out_channels"] = ds.num_classes
    margs = SimpleNamespace(**cfg)
    model = DysformerV2(margs)
    res = train_node_classifier(
        model,
        ds,
        margs,
        device=device,
        epochs=int(cfg.get("epochs", 250)),
        patience=int(cfg.get("patience", 60)),
    )
    print(f"[{cfg['dataset']} | seed={seed}] val_acc={res['val_acc']:.4f} | test_acc={res['test_acc']:.4f} | test_f1_macro={res['test_f1_macro']:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Dysformer one-click launcher")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file in configs/")
    parser.add_argument("--experiment", type=str, choices=list(EXP_MAP.keys()), default=None, help="Supplementary study or smoke test to run")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index")
    parser.add_argument("--data_dir", type=str, default=None, help="Dataset root directory (defaults to ./data or ../02_数据集_Datasets)")
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="Extra arguments forwarded to the target script")
    args = parser.parse_args()

    if args.data_dir:
        os.environ["DYSFORMER_DATA_DIR"] = os.path.abspath(args.data_dir)

    if args.experiment:
        script = os.path.join(REPO_ROOT, EXP_MAP[args.experiment])
        cmd = [sys.executable, script]
        if args.seed is not None and args.experiment not in ("q4", "plot_figs", "smoke"):
            cmd += ["--seed", str(args.seed)]
        if args.experiment not in ("plot_figs", "smoke"):
            cmd += ["--device", str(args.device)]
        cmd += args.extra
        print("Launching:", " ".join(cmd))
        raise SystemExit(subprocess.call(cmd))

    if args.config:
        run_from_yaml(args.config, seed_override=args.seed, device_id=args.device, data_dir=args.data_dir)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
