import subprocess
import sys
import time
from pathlib import Path

LOG_DIR = Path.home() / "data" / "runs"


def gpu_memory_mib():
    query = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.run(query, check=True, capture_output=True, text=True).stdout.split()[0])


def probe(batch):
    command = [sys.executable, "train.py", "--name", f"probe{batch}", "--batch", str(batch)]
    command += ["--epochs", "1", "--fraction", "0.25"]
    peak_mib, start = 0, time.time()
    with open(LOG_DIR / f"probe{batch}.log", "w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        while process.poll() is None:
            peak_mib = max(peak_mib, gpu_memory_mib())
            time.sleep(1)
    print(
        f"batch {batch}: exit {process.returncode}, peak {peak_mib} MiB, {time.time() - start:.0f} s"
    )


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for batch in (8, 16, 32):
        probe(batch)


if __name__ == "__main__":
    main()
