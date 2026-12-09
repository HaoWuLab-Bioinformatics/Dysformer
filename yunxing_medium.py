import os
import subprocess
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "2"

# use_graph 开关：辅助成对图分支（True/1 = 默认开启辅助 GraphConv 图分支；False/0 = 关闭辅助图分支）
USE_AUX_GRAPH = True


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
    workdir = os.path.join(repo_root, "medium")
    data_dir = _resolve_data_dir(repo_root)
    os.chdir(workdir)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["DYSFORMER_DATA_DIR"] = data_dir

    command = [
        python_executable, "main_new2.py",
        "--dataset", "mini",
        "--method", "Dysformer",
        "--lr", "0.001",
        "--epochs", "500",
        "--use_dhyper", "1",
        "--dh_weight", "0.1",
        "--weight_decay", "0.005",
        "--hidden_channels", "256",
        # use_graph: 辅助成对图分支（1 = 默认开启辅助 GraphConv 图分支；0 = 关闭辅助图分支）
        "--use_graph", "1" if USE_AUX_GRAPH else "0",
        "--gnn_dropout", "0.5",
        "--gnn_use_bn", "0",
        "--gnn_num_layers", "3",
        "--gnn_use_init", "0",
        "--trans_num_layers", "1",
        "--trans_use_residual", "1",
        "--trans_use_bn", "0",
        "--graph_weight", "0.5",
        "--trans_dropout", "0.5",
        "--device", "0",
        "--runs", "1",
        "--power_k", "2.0",
        "--decoder_type", "hyp",
        "--k_in", "1.0",
        "--k_out", "3.0",
        "--data_dir", data_dir,
        "--sub_dataset", "gcn_data",
        "--protocol", "semi",
        "--rand_split", "1",
        "--display_step", "1",
        "--k_e", "10",
        "--optimizer_type", "adam",
        "--hyp_optimizer_type", "radam",
        "--patience", "100",
    ]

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
