"""Steps of scripts/slurm/fetch_llava_data.sh that work on image lists (standard library only).

  list   JSON OUT                           write the image paths a LLaVA JSON file uses, one per line
  unpack ZIP ZIP_FOLDER OUT LIST PREFIX...  unpack only the listed images (checks every CRC)
  link   ROOT LIST PREFIX SOURCE...         hard-link the listed images from folders already on disk
  check  ROOT LIST                          every listed image exists and is not empty

Folders are built under a temporary name, so a folder with its final name is always complete.
Exit code 3 means that the zip file is damaged.
"""
import json
import os
import re
import shutil
import sys
import zipfile
import zlib

# Quotes inside a JSON string are escaped (\"), so this only matches real "image" keys.
IMAGE = re.compile(rb'"image"\s*:\s*("(?:[^"\\]|\\.)*")')
CHUNK = 16 << 20
OVERLAP = 4096   # longer than any image entry


def list_images(path, out):
    """Reads in chunks: json.load would need several GB of memory, too much for the login node."""
    names, rest = set(), b""
    with open(path, "rb") as f:
        while True:
            chunk = f.read(CHUNK)
            rest += chunk
            end = 0
            for m in IMAGE.finditer(rest):
                names.add(json.loads(m.group(1)))
                end = m.end()
            if not chunk:
                break
            rest = rest[max(end, len(rest) - OVERLAP):]
    bad = [n for n in names if n.startswith("/") or ".." in n.split("/")]
    if bad or not names:
        sys.exit(f"{path}: {len(names)} images, unsafe paths: {bad[:3]}")
    with open(out + ".part", "w", encoding="utf-8") as f:
        f.writelines(n + "\n" for n in sorted(names))
    os.replace(out + ".part", out)


def read_list(path, prefix=""):
    with open(path, encoding="utf-8") as f:
        return [n[len(prefix):] for n in f.read().splitlines() if n.startswith(prefix)]


def build(out, fill):
    tmp = out + ".part"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    fill(tmp)
    os.rename(tmp, out)


def unpack(zip_path, zip_folder, out, list_path, prefix, *also):
    """Images under `prefix` must all be in the zip; those under `also` are taken if they are."""
    try:
        with zipfile.ZipFile(zip_path) as z:
            have = set(z.namelist())
            names = read_list(list_path, prefix)
            missing = [n for n in names if zip_folder + n not in have]
            if missing:
                sys.exit(f"{zip_path}: {len(missing)} images are missing, e.g. {missing[0]}")
            names = sorted(set(names).union(*([n for n in read_list(list_path, p) if zip_folder + n in have]
                                              for p in also)))

            def fill(tmp):
                for d in {os.path.dirname(n) for n in names}:
                    os.makedirs(os.path.join(tmp, d), exist_ok=True)
                for n in names:
                    with z.open(zip_folder + n) as src, open(os.path.join(tmp, n), "wb") as dst:
                        shutil.copyfileobj(src, dst, 1 << 20)
            build(out, fill)
    except (zipfile.BadZipFile, zlib.error, EOFError) as e:
        print(f"{zip_path}: {e}", file=sys.stderr)
        sys.exit(3)
    print(f"ok  {out}: {len(names)} images")


def link(root, list_path, prefix, *sources):
    out = os.path.join(root, prefix.rstrip("/"))
    if os.path.isdir(out):
        print(f"ok  {out} (already there)")
        return
    # COCO 2014 calls image 000000123456.jpg COCO_train2014_000000123456.jpg
    found = {re.sub(r"^COCO_(train|val)2014_", "", n): os.path.join(s, n) for s in sources for n in os.listdir(s)}
    names = read_list(list_path, prefix)
    missing = [n for n in names if n not in found]
    if missing:
        sys.exit(f"{prefix}: {len(missing)} images are not in {', '.join(sources)}, e.g. {missing[0]}")

    def fill(tmp):
        for n in names:
            os.link(found[n], os.path.join(tmp, n))
    build(out, fill)
    print(f"ok  {out}: {len(names)} images (links)")


def check(root, list_path):
    names = read_list(list_path)
    bad = []
    for n in names:
        try:
            if os.path.getsize(os.path.join(root, n)) == 0:
                bad.append(n)
        except OSError:
            bad.append(n)
    print(f"{'BAD' if bad else 'ok '} {root}: {len(names)} images used, {len(bad)} missing or empty"
          + (f", e.g. {bad[0]}" if bad else ""))
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    {"list": list_images, "unpack": unpack, "link": link, "check": check}[sys.argv[1]](*sys.argv[2:])
