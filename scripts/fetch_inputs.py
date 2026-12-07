"""Fetch explicitly indexed provider files and fail on an unexpected digest."""
import argparse
import csv
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
import shutil

def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-manifest",type=Path,required=True)
    p.add_argument("--destination",type=Path,required=True)
    p.add_argument("--existing-only",action="store_true")
    cli=p.parse_args()
    cli.destination.mkdir(parents=True,exist_ok=True)
    with cli.source_manifest.open(newline="",encoding="utf-8") as f:
        assets=list(csv.DictReader(f))
    for item in assets:
        name,item_url=item["filename"],item["url"]
        assert Path(name).name==name and item_url.startswith("https://")
        dest=cli.destination/name
        if dest.is_file():
            if digest(dest)!=item["sha256"]:
                raise ValueError(f"Unexpected digest for existing file: {dest.name}")
            print("verified",name)
            continue
        if cli.existing_only:
            raise FileNotFoundError(dest.name)
        with NamedTemporaryFile(dir=cli.destination,delete=False) as temp:
            tmp=Path(temp.name)
            try:
                with urlopen(Request(item_url,headers={"User-Agent":"FZYC-Mol exact-input reconstruction"}),timeout=60) as src:
                    shutil.copyfileobj(src,temp)
                temp.flush()
                if digest(tmp)!=item["sha256"]:
                    raise ValueError(f"Unexpected bytes from {item_url}. Restore exact provider file using the source notes.")
                tmp.replace(dest)
            finally:
                tmp.unlink(missing_ok=True)
        print("downloaded and verified",name)

if __name__=="__main__":
    main()
