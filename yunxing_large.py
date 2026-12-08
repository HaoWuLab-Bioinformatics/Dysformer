import os
import subprocess
import sys

# Soft-TopK-Diff 开关：False = 原版 Hard-StopGrad H-DPC；True = 开启可微稀疏 Soft-TopK-Diff H-DPC（K=4）
USE_SOFT_TOPK_DIFF = False
# use_graph 开关：可选辅助成对图分支（False/0 = 默认无成对图核心 Dysformer；True/1 = 开启辅助 GraphConv 图分支）
USE_AUX_GRAPH = False


def _resolve_data_dir(repo_root: str) -> str:
    env = os.environ.get("DYSFORMER_DATA_DIR")
    if env and os.path.isdir(env):
        return env
    for cand in (
        os.path.join(repo_root, "data"),
        os.path.abspath(os.path.join(repo_root, "..", "..", "02_数据集_Datasets")),
    ):
        if os.path.isdir(cand):
            return cand
    return os.path.join(repo_root, "data")


def run_experiment():
    repo_root = os.path.dirname(os.path.abspath(__file__))
    python_executable = sys.executable
    workdir = os.path.join(repo_root, "large")
    data_dir = _resolve_data_dir(repo_root)
    os.chdir(workdir)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["CUDA_LAUNCH_BLOCKING"] = "1"
    env["DYSFORMER_DATA_DIR"] = data_dir

    if not os.path.exists("main.py"):
        print(f"[ERR] main.py not found under {workdir}")
        return

    command = [
        python_executable, "-u", "main.py",
        "--dataset", "ogbn-arxiv",
        "--method", "Dysformer",
        "--lr", "0.001",
        "--weight_decay", "0.",
        "--gnn_use_weight", "1",
        "--gnn_use_residual", "1",
        "--hidden_channels", "256",
        "--epochs", "5000",
        # use_graph: 可选辅助成对图分支（0 = 默认无成对图核心 Dysformer；1 = 开启辅助 GraphConv 图分支）
        "--use_graph", "1" if USE_AUX_GRAPH else "0",
        "--gnn_dropout", "0.5",
        "--gnn_use_bn", "1",
        "--gnn_num_layers", "3",
        "--gnn_use_init", "1",
        "--trans_num_layers", "1",
        "--trans_num_heads", "2",
        "--trans_use_residual", "1",
        "--trans_use_bn", "0",
        "--graph_weight", "0.2",
        "--trans_dropout", "0.",
        "--device", "0",
        "--runs", "30",
        "--power_k", "2.0",
        "--k_in", "2",
        "--k_out", "0.5",
        "--data_dir", data_dir,
        "--decoder_type", "hyp",
        "--sub_dataset", "gcn_data",
        "--protocol", "semi",
        "--rand_split", "1",
        "--display_step", "1",
        "--optimizer_type", "adam",
        "--hyp_optimizer_type", "radam",
        "--patience", "100",
        # 控制是否开启可微稀疏 Soft-TopK-Diff H-DPC（0: 原版 Hard-StopGrad；1: Soft-TopK-Diff）
        "--soft_topk_diff", "1" if USE_SOFT_TOPK_DIFF else "0",
    ]

    print(f"[RUN] cwd={os.getcwd()}")
    print(f"[RUN] data_dir={data_dir}")
    print(f"[RUN] soft_topk_diff={USE_SOFT_TOPK_DIFF}")

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )

    for line in process.stdout:
        print(line, end="")

    ret = process.wait()
    print(f"[DONE] child exit code = {ret}")


if __name__ == "__main__":
    run_experiment()
