import platform
import shutil
from pathlib import Path

import torch

print(
    "Python",
    platform.python_version(),
    "Torch",
    torch.__version__,
    "CUDA build",
    torch.version.cuda,
)
print("Available disk GiB", shutil.disk_usage(Path.cwd()).free // 2**30)
print("CUDA available", torch.cuda.is_available())
for i in range(torch.cuda.device_count()):
    print(
        i,
        torch.cuda.get_device_name(i),
        torch.cuda.mem_get_info(i)[0] // 2**20,
        "MiB free",
    )
