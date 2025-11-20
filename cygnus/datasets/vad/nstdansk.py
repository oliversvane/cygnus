import subprocess
from pathlib import Path
import tarfile


def download_nstdansk(dest: str = "data/nstdansk"):
    urls = [
        "https://www.nb.no/sbfil/talegjenkjenning/16kHz/da.16kHz.0611.tar.gz",
        "https://www.nb.no/sbfil/talegjenkjenning/16kHz/da.16kHz.0565-2.tar.gz",
        "https://www.nb.no/sbfil/talegjenkjenning/16kHz/da.16kHz.0565-1.tar.gz",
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
    for fname in dest.glob("*.tar.gz"):
        out_dir = dest / fname.stem.replace(".tar", "")
        if not out_dir.exists():
            with tarfile.open(fname, "r:gz") as t:
                t.extractall(dest)


download_nstdansk()
