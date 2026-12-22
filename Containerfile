# LDraw -> STEP converter with a small web GUI.
#   podman build -t printmybricks .
#   podman run --rm -p 8080:8080 printmybricks      then open http://localhost:8080
FROM docker.io/library/ubuntu:24.04

# No interactive questions during apt (tzdata asks for a time zone otherwise)
ARG DEBIAN_FRONTEND=noninteractive
ENV TZ=Etc/UTC

# OpenCASCADE needs libGL even without a display
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv ca-certificates libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir numpy scipy networkx "shapely>=2.1" "cadquery-ocp==7.9.3.1.1"
ENV PATH=/opt/venv/bin:$PATH

# Bake the official LDraw parts library into the image. If the download fails the
# image still works: missing parts are then fetched on demand from a public mirror.
# The "Update library" button in the page downloads a newer one into /data.
ARG LDRAW_URL=
COPY printmybricks/libupdate.py /app/libupdate.py
RUN LDRAW_URL="$LDRAW_URL" python /app/libupdate.py /opt/ldraw

COPY printmybricks /app/printmybricks

# 3D viewer library for the preview, served from the container (no CDN needed)
RUN python - <<'PY'
import io, tarfile, urllib.request
url = "https://registry.npmjs.org/three/-/three-0.160.0.tgz"
dest = "/app/printmybricks/static/vendor/"
try:
    tf = tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(url, timeout=120).read()))
    import os; os.makedirs(dest, exist_ok=True)
    for src, name in (("package/build/three.module.js", "three.module.js"),
                      ("package/examples/jsm/controls/OrbitControls.js", "OrbitControls.js")):
        open(dest + name, "wb").write(tf.extractfile(src).read())
    print("three.js vendored")
except Exception as e:
    print("WARNING: could not fetch three.js (%s); the preview will load it from a CDN" % e)
PY
WORKDIR /app

# /ldraw: optional mount for your own library (e.g. LeoCAD's, unzipped).
# /data:  mount a volume here to keep library updates between runs.
ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    LDRAWDIR=/ldraw:/data/ldraw:/opt/ldraw \
    LDRAW_DATA=/data \
    LDRAW_DOWNLOAD=1 \
    PRINTMYBRICKS_WORK=/tmp/printmybricks \
    PORT=8080

EXPOSE 8080
CMD ["python", "-m", "printmybricks.web"]
