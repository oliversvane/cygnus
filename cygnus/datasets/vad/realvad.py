import subprocess
from pathlib import Path
import zipfile


def download_realvad(dest: str = "data/realvad"):
    urls = [
        "https://zenodo.org/records/3928151/files/RealVADDataset.zip",
    ]

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    # Download using aria2c for robust resume/retries
    for url in urls:
        fname = dest / Path(url).name
        if not fname.exists():
            subprocess.run(
                [
                    "aria2c",
                    "--dir",
                    str(dest),
                    "--out",
                    fname.name,
                    "--continue=true",
                    "--max-connection-per-server=4",
                    "--retry-wait=5",
                    "--max-tries=0",
                    url,
                ]
            )

    # Extract after downloads are fully done
    for fname in dest.glob("*.zip"):
        out_dir = dest / fname.stem
        if not out_dir.exists():
            with zipfile.ZipFile(fname, "r") as z:
                z.extractall(out_dir)


download_realvad()
