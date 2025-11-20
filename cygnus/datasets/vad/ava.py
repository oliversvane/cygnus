import subprocess
from pathlib import Path


def download_ava_speech(dest: str = "data/ava_speech"):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    # URLs
    labels_url = "https://research.google.com/ava/download/ava_speech_labels_v1.csv"
    list_url = (
        "https://s3.amazonaws.com/ava-dataset/annotations/ava_speech_file_names_v1.txt"
    )

    labels_path = dest / "ava_speech_labels_v1.csv"
    list_path = dest / "ava_video_list_v1.0.txt"
    audio_dir = dest / "audio"
    audio_dir.mkdir(exist_ok=True)

    def fetch(url, out_path):
        if not out_path.exists():
            subprocess.run(
                [
                    "aria2c",
                    "--dir",
                    str(out_path.parent),
                    "--out",
                    out_path.name,
                    "--continue=true",
                    "--max-connection-per-server=4",
                    "--retry-wait=5",
                    "--max-tries=0",
                    url,
                ]
            )

    fetch(labels_url, labels_path)
    fetch(list_url, list_path)

    with open(list_path) as f:
        files = [x.strip() for x in f if x.strip()]

    for fname in files:
        url = f"https://s3.amazonaws.com/ava-dataset/trainval/{fname}"
        video_path = dest / fname
        audio_path = audio_dir / (Path(fname).stem + ".wav")

        if not audio_path.exists():
            fetch(url, video_path)
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(video_path),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    str(audio_path),
                ]
            )
            video_path.unlink(missing_ok=True)


download_ava_speech()
