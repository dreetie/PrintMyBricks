"""Download the official LDraw parts library (complete.zip) and unpack it.

Used when the container image is built and by the "Update library" button.
    python -m printmybricks.libupdate /opt/ldraw
"""
import io
import json
import os
import shutil
import sys
import time
import urllib.request
import zipfile

URLS = ["https://library.ldraw.org/library/updates/complete.zip",
        "https://www.ldraw.org/library/updates/complete.zip"]
# ldraw.org sits behind a firewall that rejects Python's default user agent
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) printmybricks",
           "Accept": "application/zip,*/*"}
MARKER = ".printmybricks-library.json"
# Extras next to the official library (each optional: the app works without them)
UNOFFICIAL_URLS = ["https://library.ldraw.org/library/unofficial/ldrawunf.zip"]
# LEGO design number -> part number, for Mecabricks imports (mecabricks.py)
ELEMENTS_URL = "https://cdn.rebrickable.com/media/downloads/elements.csv.gz"
ELEMENTS_FILE = "rebrickable-elements.csv.gz"


def library_info(dest):
    """What is installed in `dest`: part count and when it was downloaded."""
    parts = os.path.join(dest, "parts")
    if not os.path.isdir(parts):
        return None
    info = {"path": dest, "parts": sum(1 for f in os.listdir(parts) if f.lower().endswith(".dat"))}
    try:
        with open(os.path.join(dest, MARKER)) as f:
            info.update(json.load(f))
    except (OSError, ValueError):
        pass
    return info


def download(dest, progress=None, attempts=3):
    """Download and install the library into `dest`, replacing what is there only
    after the new copy is complete. `progress(done_bytes, total_bytes)` is optional."""
    urls = [os.environ.get("LDRAW_URL")] if os.environ.get("LDRAW_URL") else []
    urls += URLS
    errors = []
    for url in urls:
        for attempt in range(attempts):
            try:
                data = _fetch(url, progress)
                _install(data, dest, url)
                install_extras(dest)
                return library_info(dest)
            except Exception as e:  # network or zip problem: retry, then next url
                errors.append(f"{url}: {e}")
                time.sleep(2)
    raise RuntimeError("could not download the LDraw library (" + "; ".join(errors[-2:]) + ")")


def _fetch(url, progress):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=600) as r:
        total = int(r.headers.get("Content-Length") or 0)
        buf = io.BytesIO()
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            buf.write(chunk)
            if progress:
                progress(buf.tell(), total)
    return buf.getvalue()


def _install(data, dest, url):
    parent = os.path.dirname(os.path.abspath(dest)) or "."
    os.makedirs(parent, exist_ok=True)
    tmp = os.path.join(parent, ".ldraw-new")
    shutil.rmtree(tmp, ignore_errors=True)
    zipfile.ZipFile(io.BytesIO(data)).extractall(tmp)
    root = None
    for r, dirs, _ in os.walk(tmp):       # the folder holding parts/ and p/
        if "parts" in dirs and "p" in dirs:
            root = r
            break
    if root is None:
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError("the download does not look like an LDraw library")
    with open(os.path.join(root, MARKER), "w") as f:
        json.dump({"downloaded": time.strftime("%Y-%m-%d %H:%M"), "source": url}, f)
    old = dest + ".old"
    shutil.rmtree(old, ignore_errors=True)
    if os.path.exists(dest):
        os.rename(dest, old)
    os.rename(root, dest)
    shutil.rmtree(old, ignore_errors=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return library_info(dest)


def install_extras(dest):
    """The unofficial LDraw parts (dest/Unofficial; the official ones win where both have
    a file) and Rebrickable's element list. Failures are reported, not raised."""
    notes = []
    for url in UNOFFICIAL_URLS:
        try:
            data = _fetch(url, None)
            tmp = os.path.join(dest, ".unofficial-new")
            shutil.rmtree(tmp, ignore_errors=True)
            zipfile.ZipFile(io.BytesIO(data)).extractall(tmp)
            shutil.rmtree(os.path.join(dest, "Unofficial"), ignore_errors=True)
            os.rename(tmp, os.path.join(dest, "Unofficial"))
            notes.append("unofficial parts installed")
            break
        except Exception as e:
            notes.append(f"unofficial parts not installed ({e})")
    try:
        data = _fetch(ELEMENTS_URL, None)
        with open(os.path.join(dest, ELEMENTS_FILE), "wb") as f:
            f.write(data)
        notes.append("Rebrickable element list installed")
    except Exception as e:
        notes.append(f"Rebrickable element list not installed ({e})")
    return notes


def main():
    dest = sys.argv[1] if len(sys.argv) > 1 else "/opt/ldraw"
    try:
        info = download(dest)
        print(f"LDraw library installed in {dest} ({info['parts']} part files)", flush=True)
        if os.path.isdir(os.path.join(dest, "Unofficial")):
            print("  with the unofficial parts", flush=True)
    except Exception as e:
        print(f"WARNING: {e}; parts will be fetched on demand", flush=True)


if __name__ == "__main__":
    main()
