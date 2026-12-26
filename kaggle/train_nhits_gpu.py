"""Run the global N-HiTS backtest on a Kaggle GPU (larger model, more epochs, every-week refits).

Push with:  kaggle kernels push -p kaggle/
The script clones this repo and the three hubs' target data, then runs only the
N-HiTS component with GPU settings. Download results/backtest/*/*__G.parquet and
commit them; evaluate.py picks them up like any other component file.
"""
import os
import subprocess
import sys

REPO = os.environ.get("RESPCAST_REPO", "https://github.com/jumaadams-research/respcast")
subprocess.run(["git", "clone", "-q", REPO, "respcast"], check=True)
os.makedirs("hubs", exist_ok=True)
for r in ["cdcepi/FluSight-forecast-hub", "CDCgov/covid19-forecast-hub", "CDCgov/rsv-forecast-hub"]:
    n = r.split("/")[1]
    subprocess.run(f"git clone -q --filter=blob:none --sparse https://github.com/{r} hubs/{n} && "
                   f"cd hubs/{n} && git sparse-checkout set target-data", shell=True, check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "respcast/requirements.txt"], check=True)
os.environ.update(RESPCAST_ACCEL="gpu", RESPCAST_NHITS_REFIT="1", RESPCAST_HUBS=os.path.abspath("hubs"))
sys.path.insert(0, "respcast/scripts"); sys.path.insert(0, "respcast")
import backtest  # noqa: E402
backtest.GROUPS["G"] = ["nhits-global"]
backtest.run(["flu", "covid", "rsv"], backtest.GROUPS["G"], "G")
