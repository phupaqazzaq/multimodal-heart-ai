"""Extract PTB-XL top-level files and records100/ (skip records500/) from the official zip.

Usage:  python -I ptbxl_extract.py <zip> <dest_dir>
Strips the long top folder name so files land in <dest_dir>/records100/..., <dest_dir>/ptbxl_database.csv.
Written by the data-engineer agent (AI). Not checked by a human.
"""
import os
import sys
import time
import zipfile


def main(zp, dest):
    t = time.time()
    n = skipped = 0
    dest_abs = os.path.abspath(dest)
    with zipfile.ZipFile(zp) as z:
        for info in z.infolist():
            parts = info.filename.split("/", 1)
            if len(parts) < 2 or not parts[1] or info.is_dir():
                continue
            rel = parts[1]
            if rel.startswith("records500/"):
                skipped += 1
                continue
            if "/" in rel and not rel.startswith("records100/"):
                skipped += 1
                continue
            target = os.path.abspath(os.path.join(dest, rel))
            if not target.startswith(dest_abs + os.sep):
                raise ValueError(f"unsafe path {info.filename}")
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                dst.write(src.read())
            n += 1
    print(f"extracted {n} files, skipped {skipped}, {time.time() - t:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
