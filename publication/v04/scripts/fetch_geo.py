"""Download verified GEO inputs only when absent. Never replace an existing file."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import shutil

data = Path(__file__).resolve().parents[1] / "data"
for row in (data / "SHA256SUMS").read_text().splitlines():
    expected, name = row.split()
    path = data / name
    if path.exists():
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected existing file: {path}. Check the source before continuing.")
        print("Verified", name)
        continue
    acc = name.split("_")[0]
    section = "matrix" if name.endswith("_series_matrix.txt.gz") else "suppl"
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{acc[:-3]}nnn/{acc}/{section}/{name}"
    print("Downloading", url, flush=True)
    with NamedTemporaryFile(dir=data, suffix=".part") as tmp:
        with urlopen(url, timeout=120) as response:
            shutil.copyfileobj(response, tmp)
        tmp.flush()
        if sha256(Path(tmp.name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}. Verify the GEO release.")
        with path.open("xb") as saved:
            tmp.seek(0)
            shutil.copyfileobj(tmp, saved)
    print("Verified", name)
