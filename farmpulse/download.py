"""Fetch the INRAE dataset (doi 10.15454/52J8YS) into $FARMPULSE_DATA_DIR/inrae_main.

    python -m farmpulse.download            # downloads from Dataverse
    python -m farmpulse.download path.zip   # or unzips a dataverse_files.zip you already have

Then retrain with ``python -m farmpulse.train --source inrae``.
"""
import shutil
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from .data import INRAE_DIR, INRAE_FILES

INRAE_DOI = "10.15454/52J8YS"


def unzip_flat(zpath, out, keep):
    with zipfile.ZipFile(zpath) as z:
        for member in z.infolist():
            name = Path(member.filename).name
            if member.is_dir() or name not in keep:
                continue
            with z.open(member) as src, open(out / name, "wb") as dst:
                shutil.copyfileobj(src, dst)


def download(zpath: Path):
    with urllib.request.urlopen(f"https://doi.org/{INRAE_DOI}", timeout=60) as r:
        host = "https://" + r.geturl().split("/")[2]
    query = urllib.parse.urlencode({"persistentId": f"doi:{INRAE_DOI}"})
    url = f"{host}/api/access/dataset/:persistentId/?{query}"
    print("downloading", url)
    with urllib.request.urlopen(url, timeout=900) as r, open(zpath, "wb") as fh:
        shutil.copyfileobj(r, fh, 1 << 20)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    INRAE_DIR.mkdir(parents=True, exist_ok=True)
    if argv:
        unzip_flat(Path(argv[0]), INRAE_DIR, set(INRAE_FILES))
    else:
        zpath = INRAE_DIR / "inrae.zip"
        download(zpath)
        unzip_flat(zpath, INRAE_DIR, set(INRAE_FILES))
        zpath.unlink()
    missing = [f for f in INRAE_FILES if not (INRAE_DIR / f).exists()]
    print("missing:", missing) if missing else print("INRAE data ready in", INRAE_DIR)


if __name__ == "__main__":
    main()
