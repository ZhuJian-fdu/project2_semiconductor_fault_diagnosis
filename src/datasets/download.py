import http.client
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

PHM = "https://drive.usercontent.google.com/download?id=15Jx9Scq9FqpIGn8jbAQB_lcHSXvIoPzb&export=download&confirm=t"


def phm_download():
    """官方压缩包分块续传，校验 Content-Range。"""
    p = Path("data/raw/phm2018")
    p.mkdir(exist_ok=True, parents=True)
    archive = p / "phm_data_challenge_2018.tar.gz"
    size = 5357121884
    if archive.exists() and archive.stat().st_size == size:
        return archive
    chunk = 32 * 1024**2

    def get(i):
        f = p / f"{i}.part"
        end = min(size, i + chunk)
        for attempt in range(5):
            start = i + (f.stat().st_size if f.exists() else 0)
            if start == end:
                return f
            try:
                with urlopen(
                    Request(PHM, headers={"Range": f"bytes={start}-{end - 1}"}),
                    timeout=90,
                ) as response:
                    if (
                        response.headers.get("Content-Range")
                        != f"bytes {start}-{end - 1}/{size}"
                    ):
                        raise ValueError(
                            "Check Google Drive access, see data/README.md"
                        )
                    with f.open("ab") as out:
                        shutil.copyfileobj(response, out)
            except (OSError, http.client.IncompleteRead):
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
        if f.stat().st_size != end - i:
            raise OSError(f)
        return f

    with ThreadPoolExecutor(10) as pool:
        files = list(pool.map(get, range(0, size, chunk)))
    with archive.with_suffix(".tmp").open("wb") as out:
        for f in files:
            with f.open("rb") as src:
                shutil.copyfileobj(src, out)
    archive.with_suffix(".tmp").replace(archive)
    for f in files:
        f.unlink()
    return archive
