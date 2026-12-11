"""Section 3 of the notebook: find the INRAE CSVs and the MmCows folder.

Same logic as the repo: the INRAE CSVs come from the input folder; MmCows comes from the input folder, a zip in the
input folder, or a selective download from Hugging Face.
"""
import time
import zipfile

from config import INPUT_ROOT, MM_PARTS, MM_ROOT, MM_URL


INRAE_NAMES = [f"dataset{i}-1.csv" for i in range(1, 5)]


def extract_inrae_from_zip(input_root=INPUT_ROOT):
    """If the INRAE CSVs are only inside a zip in the input folder, extract them once to <input>/inrae/."""
    if not input_root.exists() or next(input_root.rglob("dataset4-1.csv"), None) is not None:
        return
    for z in sorted(input_root.rglob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            members = [m for m in zf.infolist() if not m.is_dir() and m.filename.rsplit("/", 1)[-1] in INRAE_NAMES]
            if len(members) == len(INRAE_NAMES):
                target = input_root / "inrae"
                print(f"extracting the INRAE files from {z.name} to {target}")
                for m in members:
                    m.filename = m.filename.rsplit("/", 1)[-1]   # flatten any folder inside the zip
                    zf.extract(m, target)
                return


def find_inrae_paths(input_root=INPUT_ROOT):
    extract_inrae_from_zip(input_root)
    data_path = input_root / "datasets/alimohab/rl-data"
    if not data_path.exists():
        data_path = next((p.parent for p in input_root.rglob("dataset4-1.csv")), data_path)
    inrae_paths = {f"dataset{i}-1.csv": data_path / f"dataset{i}-1.csv" for i in range(1, 5)}

    for path in inrae_paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"{path} (put the INRAE files dataset1-1.csv ... dataset4-1.csv in {input_root})")
        print(path)
    return inrae_paths


def find_mm_root(input_root=INPUT_ROOT, mm_root=MM_ROOT):
    for base in [input_root, mm_root]:
        if base.exists():
            for p in base.rglob("uwb"):
                if p.is_dir() and p.parent.name == "main_data":
                    return p.parent.parent
    return None


def extract_from_input_zip(input_root=INPUT_ROOT, mm_root=MM_ROOT, parts=MM_PARTS):
    for z in sorted(input_root.rglob("*.zip")) if input_root.exists() else []:
        with zipfile.ZipFile(z) as zf:
            members = [m for m in zf.infolist() if any(part in m.filename for part in parts) and not m.is_dir()]
            if members:
                print(f"extracting {len(members)} MmCows files from {z.name}")
                for m in members:
                    zf.extract(m, mm_root)
                return True
    return False


def download_mm_parts(url=MM_URL, mm_root=MM_ROOT, parts=MM_PARTS):
    import fsspec
    start = time.time()
    with fsspec.open(url, "rb", block_size=32 * 2**20).open() as remote:
        with zipfile.ZipFile(remote) as z:
            members = [m for m in z.infolist() if any(part in m.filename for part in parts) and not m.is_dir()]
            total = sum(m.file_size for m in members)
            print(f"downloading {len(members)} files ({total / 2**20:.0f} MB) of {len(z.infolist())} in sensor_data.zip")
            done = 0
            for i, m in enumerate(members, 1):
                z.extract(m, mm_root)
                done += m.file_size
                if i % 50 == 0 or i == len(members):
                    print(f"  {i}/{len(members)} files, {done / 2**20:.0f} MB, {time.time() - start:.0f} s")


def get_mm_root(input_root=INPUT_ROOT, mm_root=MM_ROOT, allow_download=True):
    """Returns the MmCows folder, or None (then the run continues with INRAE only)."""
    root = find_mm_root(input_root, mm_root)
    if root is None and extract_from_input_zip(input_root, mm_root):
        root = find_mm_root(input_root, mm_root)
    if root is None and allow_download:
        try:
            download_mm_parts(mm_root=mm_root)
            root = find_mm_root(input_root, mm_root)
        except Exception as e:
            print("MmCows download failed:", e)

    print("MmCows folder:", root)
    if root is not None:
        for part in MM_PARTS:
            folder = root / part
            print(f"  {part:30s} {len(list(folder.rglob('*.*'))) if folder.exists() else 0} files")
    else:
        print("WARNING: continuing with INRAE only. Every method must then load these same files, "
              "so results stay comparable.")
    return root
