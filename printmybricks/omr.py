"""Find and download sets from the LDraw.org Official Model Repository (OMR).

The OMR (https://library.ldraw.org/omr) holds LDraw models of official LEGO sets, made by
volunteers and shared under CC BY (newer files 4.0, older ones "CCAL version 2.0" =
CC BY 2.0). Nothing is bundled with PrintMyBricks: the set list and each model are
downloaded from ldraw.org when asked for.

ldraw.org has no API for this, so the set list is read from its web pages:
- /omr/sets?page=N   the set list, 25 sets a page (number, name, theme, year, models)
- /omr/sets/<id>     one set: its models (main model, alternates), author, file name
- /library/omr/<file.mpd>   the model file itself
The set list is kept in a small JSON file for a week, so a search after the first one is
instant and doesn't load ldraw.org.
"""
import html
import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "https://library.ldraw.org"
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) printmybricks"}
INDEX_MAX_AGE = 7 * 24 * 3600
SAFE_FILE = re.compile(r"^[\w\-. ]{1,120}\.(mpd|ldr)$", re.I)

_lock = threading.Lock()
_index = None          # {"time": t, "sets": [...]}
_building = False


def _get(url, timeout=30):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def _text(s):
    return " ".join(html.unescape(re.sub(r"(?s)<[^>]+>", " ", s)).split())


# ------------------------------------------------------------------ set list
def parse_set_list(page):
    """Sets on one page of /omr/sets: [{id, number, name, theme, year, models}]."""
    sets = {}
    for rid, col, cell in re.findall(
            r'wire:key="[^"]*\.table\.record\.(\d+)\.column\.([\w.]+)"[^>]*>(.*?)</td>', page, re.S):
        sets.setdefault(rid, {"id": int(rid)})[col] = _text(cell) or ""
    out = []
    for s in sets.values():
        if not s.get("number"):
            continue
        try:
            models = int(s.get("models_count") or 0)
        except ValueError:
            models = 0
        out.append({"id": s["id"], "number": s["number"], "name": s.get("name", ""),
                    "theme": s.get("theme.name", ""), "year": s.get("year", ""), "models": models})
    return out


def _page_count(page):
    m = re.search(r"([\d,]+)\s+results", _text(page) or "")
    total = int(m.group(1).replace(",", "")) if m else 0
    return max(1, -(-total // 25)), total


def build_index(progress=None, workers=6):
    """Read the whole set list from ldraw.org (about 60 pages)."""
    first = _get(f"{BASE}/omr/sets")
    pages, _ = _page_count(first)
    found = {s["id"]: s for s in parse_set_list(first)}
    done = [1]

    def one(n):
        for attempt in range(3):
            try:
                return parse_set_list(_get(f"{BASE}/omr/sets?page={n}"))
            except Exception:
                time.sleep(1 + attempt)
        return []

    with ThreadPoolExecutor(workers) as ex:
        for sets in ex.map(one, range(2, pages + 1)):
            for s in sets:
                found[s["id"]] = s
            done[0] += 1
            if progress:
                progress(done[0], pages)
    return {"time": time.time(), "sets": sorted(found.values(), key=lambda s: _natural(s["number"]))}


def _natural(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def _index_path(data_dir):
    return os.path.join(data_dir, "omr-sets.json")


def load_index(data_dir):
    global _index
    if _index is None:
        try:
            with open(_index_path(data_dir), encoding="utf-8") as f:
                _index = json.load(f)
        except (OSError, ValueError):
            pass
    return _index


def ensure_index(data_dir, refresh=False):
    """The set list, read from ldraw.org when there is none yet or it is a week old.
    A stale list is used straight away and refreshed in the background."""
    global _index, _building
    idx = load_index(data_dir)
    fresh = idx and time.time() - idx.get("time", 0) < INDEX_MAX_AGE and not refresh

    def build():
        global _index, _building
        try:
            new = build_index()
            if len(new["sets"]) >= 0.8 * len((_index or {}).get("sets") or []):
                _index = new
                os.makedirs(data_dir, exist_ok=True)
                tmp = _index_path(data_dir) + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(new, f)
                os.replace(tmp, _index_path(data_dir))
        finally:
            _building = False

    build_now = False
    with _lock:
        if fresh or _building:
            pass
        elif idx:                        # old list: use it, refresh in the background
            _building = True
            threading.Thread(target=build, daemon=True).start()
        else:                            # no list yet: this search waits for it
            _building = build_now = True
    if build_now:
        build()
    return _index


def search(data_dir, q, limit=40):
    """Sets whose number or name match every word of q. A set number (76906 or 76906-1)
    puts that set first."""
    idx = ensure_index(data_dir) or {"sets": []}
    words = [w for w in re.split(r"\s+", (q or "").strip().lower()) if w]
    if not words:
        return []
    hits = []
    for s in idx["sets"]:
        hay = f"{s['number']} {s['name']} {s['theme']} {s['year']}".lower()
        if all(w in hay for w in words):
            num = s["number"].lower()
            rank = 0 if num in (words[0], words[0] + "-1") else 1 if num.startswith(words[0]) else 2
            hits.append((rank, _natural(s["number"]), s))
    hits.sort(key=lambda h: (h[0], h[1]))
    return [h[2] for h in hits[:limit]]


# ------------------------------------------------------------------ one set
def set_models(set_id):
    """The models of one set: [{id, title, author, file, image, missing}] plus the set title."""
    page = _get(f"{BASE}/omr/sets/{int(set_id)}")
    title = ""
    m = re.search(r"<title>[^<]*?-\s*([^<|]+?)\s*\|", page)
    if m:
        title = html.unescape(m.group(1))
    # each model card: picture (named after the model file), title, author, flags, Download
    models = []
    for mid, fname in re.findall(r'media/omr_models/(\d+)/([^"?/]+)\.png', page):
        if any(x["id"] == int(mid) for x in models):
            continue
        models.append({"id": int(mid), "file": urllib.parse.unquote(fname) + ".mpd"})
    # titles of the pictures, in the same order: "<number> - <set name> - <model name>"
    names = [html.unescape(t) for t in re.findall(r'<img[^>]+media/omr_models/[^>]+title="([^"]+)"', page)]
    seen = []
    for n in names:
        if n not in seen:
            seen.append(n)
    text = [l.strip() for l in html.unescape(re.sub(r"(?s)<[^>]+>", "\n",
            re.sub(r"(?s)<(script|style)[^>]*>.*?</\1>", "", page))).splitlines() if l.strip()]
    authors = [text[i + 1] for i, l in enumerate(text[:-1]) if l == "Author:"]
    def flags(i):
        out = []
        blocks = [j for j, l in enumerate(text) if l == "Author:"]
        if i >= len(blocks):
            return out
        seg = text[blocks[i]: blocks[i + 1] if i + 1 < len(blocks) else len(text)]
        for k, l in enumerate(seg[:-1]):
            if l.startswith("Missing ") and seg[k + 1] == "Yes":
                out.append(l[len("Missing "):].lower())
        return out
    for i, mdl in enumerate(models):
        mdl["title"] = seen[i].split(" - ")[-1] if i < len(seen) else mdl["file"]
        mdl["author"] = authors[i] if i < len(authors) else ""
        mdl["missing"] = flags(i)
        mdl["image"] = f"{BASE}/media/omr_models/{mdl['id']}/conversions/{urllib.parse.quote(mdl['file'][:-4])}-thumb.png"
    return {"id": int(set_id), "title": title, "models": models, "url": f"{BASE}/omr/sets/{int(set_id)}"}


def download(file_name):
    """The text of one OMR model file (.mpd)."""
    if not SAFE_FILE.match(file_name or ""):
        raise ValueError("not an OMR model file name")
    return _get(f"{BASE}/library/omr/{urllib.parse.quote(file_name)}", timeout=60)
