"""Locate LDraw files in a local library, optionally fetching missing ones from a mirror."""
import os
import urllib.request

MIRROR = "https://raw.githubusercontent.com/gkjohnson/ldraw-parts-library/master/complete/ldraw/"
SUBDIRS = ["parts", "p", "models", "", "Unofficial/parts", "Unofficial/p"]


class Library:
    def __init__(self, roots=(), cache_dir=None, allow_download=False):
        self.roots = [r for r in roots if r]
        self.cache_dir = cache_dir
        self.allow_download = allow_download and cache_dir
        if cache_dir:
            self.roots.append(cache_dir)
        self._memo = {}

    def _candidates(self, name):
        name = name.replace("\\", "/").strip()
        variants = {name, name.lower()}
        for root in self.roots:
            for sub in SUBDIRS:
                for v in variants:
                    yield os.path.join(root, sub, v)

    def find(self, name, relative_to=None):
        if os.path.isabs(name) and os.path.isfile(name):
            return name
        key = name.lower().replace("\\", "/")
        if key in self._memo:
            return self._memo[key]
        paths = []
        if relative_to:
            paths.append(os.path.join(os.path.dirname(relative_to), name.replace("\\", "/")))
        paths.extend(self._candidates(name))
        for p in paths:
            if os.path.isfile(p):
                self._memo[key] = p
                return p
        if self.allow_download:
            p = self._download(key)
            if p:
                self._memo[key] = p
                return p
        self._memo[key] = None
        return None

    def _download(self, key):
        for sub in ["parts", "p"]:
            url = MIRROR + sub + "/" + key
            dest = os.path.join(self.cache_dir, sub, key)
            try:
                with urllib.request.urlopen(url, timeout=30) as r:
                    data = r.read()
            except Exception:
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "wb") as f:
                f.write(data)
            return dest
        return None
