"""Download ImageNet-1k train and store it at 224x224, the way adpo/data.py reads it.

  python -m scripts.prepare_imagenet --out DIR [--workers N]     (inside a Slurm job)
  python -m scripts.prepare_imagenet --check                     (access test, on the login node)

Source: timm/imagenet-1k-wds on Hugging Face (1,281,167 images in 1024 tar shards, 146 GB). It is
gated: accept the ImageNet terms on its page and log in with `huggingface-cli login` first.
The shards are streamed, so the 146 GB never touch the disk. Every image goes through the
geometric part of clip_pixel_transform (shorter side to 224, bicubic, centre crop 224) and is saved
as JPEG at quality 95 without chroma subsampling (about 43 GB; mean error 1.8/255, PSNR 40 dB,
measured on COCO). data.py's own Resize/CenterCrop are then no-ops, so training sees the same
pixels apart from this re-encoding.

Images are written to DIR.part/<shard>/ (a shard folder appears only when complete), and DIR.part
is renamed to DIR once all 1,281,167 images are there. Interrupted? Run again: finished shards
are skipped.
"""
import argparse
import io
import os
import shutil
import sys
import tarfile
import time
from multiprocessing import Pool

REPO = "timm/imagenet-1k-wds"
REVISION = "cdf403ce12f01022a0c36e584e588c0b9cebc4af"
SHARDS = 1024
TOTAL = 1281167
IMAGE_EXT = (".jpg", ".jpeg", ".png")
PAGE = f"https://huggingface.co/datasets/{REPO}"


class AccessError(Exception):
    pass


def shard_url(i):
    endpoint = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    return f"{endpoint}/datasets/{REPO}/resolve/{REVISION}/imagenet1k-train-{i:04d}.tar"


def token():
    from huggingface_hub import get_token
    return get_token()


def open_url(url, tok):
    import requests
    r = requests.get(url, headers={"Authorization": f"Bearer {tok}"} if tok else {}, stream=True,
                     timeout=60)
    if r.status_code in (401, 403):
        r.close()
        raise AccessError(f"no access to {REPO} (HTTP {r.status_code}): accept the terms at {PAGE} "
                          "and run huggingface-cli login (see README)")
    r.raise_for_status()
    r.raw.decode_content = True
    return r


def center_224(img, size=224):
    """Resize(size, bicubic) + CenterCrop(size) exactly as torchvision does them on a PIL image."""
    from PIL import Image
    w, h = img.size
    short, long = (w, h) if w <= h else (h, w)
    new_short, new_long = size, int(size * long / short)
    new_w, new_h = (new_short, new_long) if w <= h else (new_long, new_short)
    if (new_w, new_h) != (w, h):
        img = img.resize((new_w, new_h), Image.BICUBIC)
    top, left = int(round((new_h - size) / 2.0)), int(round((new_w - size) / 2.0))
    return img.crop((left, top, left + size, top + size))


def shrink(data, quality):
    from PIL import Image
    img = center_224(Image.open(io.BytesIO(data)).convert("RGB"))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality, subsampling=0)   # 4:4:4: no colour blur
    return buf.getvalue()


class Counted(io.RawIOBase):
    """Counts the bytes read, to catch a stream that ends early on a member boundary."""
    def __init__(self, raw):
        self.raw, self.n = raw, 0

    def readable(self):
        return True

    def readinto(self, b):
        data = self.raw.read(len(b))
        b[:len(data)] = data
        self.n += len(data)
        return len(data)


def one_shard(i, tok, part, tmp_root, quality):
    final = os.path.join(part, f"{i:04d}")
    tmp = os.path.join(tmp_root, f"{i:04d}")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    n = 0
    with open_url(shard_url(i), tok) as r:
        size = int(r.headers.get("Content-Length", 0))
        stream = Counted(r.raw)
        with tarfile.open(fileobj=stream, mode="r|") as tar:
            for m in tar:
                if not (m.isfile() and m.name.lower().endswith(IMAGE_EXT)):
                    continue
                key = os.path.splitext(os.path.basename(m.name))[0]
                with open(os.path.join(tmp, key + ".jpg"), "wb") as f:
                    f.write(shrink(tar.extractfile(m).read(), quality))
                n += 1
        while stream.read(1 << 20):   # the tar end padding
            pass
        if size and stream.n != size:
            raise IOError(f"shard {i}: got {stream.n} of {size} bytes")
    if n == 0:
        raise IOError(f"shard {i}: no images")
    os.rename(tmp, final)
    return n


def work(job):
    i, tok, part, tmp_root, quality = job
    final = os.path.join(part, f"{i:04d}")
    if os.path.isdir(final):
        return i, len(os.listdir(final)), None
    for attempt in range(6):
        try:
            return i, one_shard(i, tok, part, tmp_root, quality), None
        except AccessError as e:
            return i, 0, str(e)
        except Exception as e:   # broken connection, truncated stream: start the shard again
            err = f"shard {i}: {type(e).__name__}: {e}"
            print(f"   retry {attempt + 1}: {err}", flush=True)
            time.sleep(min(10 * 2 ** attempt, 300))
    return i, 0, err


def check():
    with open_url(shard_url(0), token()):
        pass
    print(f"ok  access to {REPO}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", help="final folder, e.g. $DATA/imagenet/train")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--check", action="store_true", help="only test access")
    a = ap.parse_args()
    if a.check:
        return check()
    if not a.out:
        ap.error("--out is required")
    out = os.path.abspath(a.out)
    if os.path.isdir(out):
        print(f"ok  {out} is already complete")
        return
    part, tmp_root = out + ".part", os.path.join(os.path.dirname(out), ".tmp")
    os.makedirs(part, exist_ok=True)
    shutil.rmtree(tmp_root, ignore_errors=True)
    os.makedirs(tmp_root)
    tok = token()
    check()
    jobs = [(i, tok, part, tmp_root, a.quality) for i in range(SHARDS)]
    done = images = 0
    start = time.time()
    errors = []
    with Pool(a.workers) as pool:
        for i, n, err in pool.imap_unordered(work, jobs):
            if err:
                errors.append(err)
                if err.startswith("no access"):
                    pool.terminate()
                    break
                continue
            done += 1
            images += n
            if done % 8 == 0 or done == SHARDS:
                rate = images / max(time.time() - start, 1)
                print(f"..  {done}/{SHARDS} shards, {images} images, {rate:.0f} images/s", flush=True)
    shutil.rmtree(tmp_root, ignore_errors=True)
    if errors:
        sys.exit("error: " + "\n".join(errors[:5]) + "\nrun again: finished shards are kept")
    if images != TOTAL:
        sys.exit(f"error: {images} images instead of {TOTAL}")
    os.rename(part, out)
    print(f"ok  {out}: {images} images")


if __name__ == "__main__":
    try:
        main()
    except AccessError as e:
        sys.exit(f"error: {e}")
