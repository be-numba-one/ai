#!/usr/bin/env python3
"""Auto-deploy image GHCR di VPS berdasarkan digest.

Timer systemd user menjalankan script ini tiap 5 menit. Script membaca digest
manifest `latest` di GHCR (token pull dari file rahasia di server), membandingkannya
dengan digest yang tercatat, dan hanya saat berubah: pull persis digest itu,
verifikasi hash manifest, tag ke image lokal, restart unit, lalu health check.
Gagal di tengah jalan mengembalikan image sebelumnya. Hanya memakai Python stdlib
dan perintah `podman`/`systemctl --user` yang sudah tersedia di VPS.

Satu script untuk beberapa service: identitas service diberikan lewat env var
(lihat cinta-fe-autodeploy.service dan cinta-ai-autodeploy.service).
"""
import base64
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

IMAGE = os.environ.get("CINTA_FE_IMAGE", "ghcr.io/be-numba-one/frontend")
REPO_PATH = IMAGE.split("/", 1)[1] if "/" in IMAGE else IMAGE
TAG = os.environ.get("CINTA_FE_TAG", "latest")
LOCAL_TAG = os.environ.get("CINTA_FE_LOCAL_TAG", "localhost/cinta-laundry-frontend:latest")
UNIT = os.environ.get("CINTA_FE_UNIT", "cinta-laundry-frontend.service")
HEALTH_URL = os.environ.get(
    "CINTA_HEALTH_URL", os.environ.get("CINTA_FE_HEALTH_URL", "https://cinta.zuxler.my.id/")
)
HEALTH_HOST = os.environ.get("CINTA_HEALTH_HOST", "")
HEALTH_REQUIRE_CSP = os.environ.get("CINTA_HEALTH_REQUIRE_CSP", "1") == "1"
HEALTH_RETRIES = int(os.environ.get("CINTA_HEALTH_RETRIES", "20"))
STATE_PREFIX = os.environ.get("CINTA_STATE_PREFIX", "frontend")
TOKEN_FILE = Path(os.environ.get("CINTA_GHCR_TOKEN_FILE", "~/.config/cinta/ghcr-token")).expanduser()
GHCR_USER = os.environ.get("CINTA_GHCR_USER", "ftdaily")
STATE_DIR = Path(os.environ.get("CINTA_STATE_DIR", "~/.local/state/cinta-autodeploy")).expanduser()

ACCEPT = ", ".join([
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.docker.distribution.manifest.v2+json",
])


def log(message):
    print(f"[cinta-autodeploy:{STATE_PREFIX}] {message}", flush=True)


def run(cmd, input_text=None, timeout=900):
    result = subprocess.run(
        cmd, input=input_text, capture_output=True, text=True, timeout=timeout
    )
    if result.returncode != 0:
        tail = (result.stderr or result.stdout).strip().splitlines()[-5:]
        raise RuntimeError(f"{' '.join(cmd[:2])} gagal: {'; '.join(tail)}")
    return result.stdout.strip()


def http_get(url, headers=None, timeout=30):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.headers, resp.read()


def registry_token(pat):
    basic = base64.b64encode(f"{GHCR_USER}:{pat}".encode()).decode()
    url = (
        "https://ghcr.io/token?service=ghcr.io"
        f"&scope=repository:{REPO_PATH}:pull"
    )
    _, body = http_get(url, {"Authorization": f"Basic {basic}", "Accept": "application/json"})
    return json.loads(body)["token"]


def remote_digest(bearer):
    headers, body = http_get(
        f"https://ghcr.io/v2/{REPO_PATH}/manifests/{TAG}",
        {"Authorization": f"Bearer {bearer}", "Accept": ACCEPT},
    )
    digest = headers.get("Docker-Content-Digest", "")
    actual = "sha256:" + hashlib.sha256(body).hexdigest()
    if not digest or actual != digest:
        raise RuntimeError(f"digest manifest tidak cocok (header={digest!r}, hitung={actual!r})")
    return digest


def read_state(name):
    p = STATE_DIR / name
    return p.read_text().strip() if p.exists() else ""


def image_id(ref):
    try:
        return run(["podman", "inspect", "--format", "{{.Id}}", ref], timeout=60)
    except Exception:
        return ""


def healthy():
    headers = {"User-Agent": "cinta-autodeploy/1.0"}
    if HEALTH_HOST:
        headers["Host"] = HEALTH_HOST
    req = urllib.request.Request(HEALTH_URL, headers=headers)
    with urllib.request.urlopen(req, timeout=10) as resp:
        keys = {k.lower() for k in resp.headers.keys()}
        return resp.status == 200 and (not HEALTH_REQUIRE_CSP or "content-security-policy" in keys)


STATE_DIR.mkdir(parents=True, exist_ok=True)
lock = open(STATE_DIR / f"{STATE_PREFIX}.lock", "w")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    log("instance lain sedang berjalan, keluar")
    sys.exit(0)

prev_image_id = ""
try:
    if not TOKEN_FILE.exists() or not TOKEN_FILE.read_text().strip():
        log(f"token GHCR belum dipasang di {TOKEN_FILE}; deploy dilewati")
        sys.exit(1)
    pat = TOKEN_FILE.read_text().strip()

    digest = remote_digest(registry_token(pat))
    deployed_digest = read_state(f"{STATE_PREFIX}.digest")
    if digest == deployed_digest:
        log(f"digest {digest[7:19]} sudah ter-deploy, tidak ada perubahan")
        sys.exit(0)

    prev_image_id = image_id(LOCAL_TAG)
    log(f"deploy baru: {deployed_digest[7:19] or '<none>'} -> {digest[7:19]}")

    run(["podman", "login", "ghcr.io", "-u", GHCR_USER, "--password-stdin"],
        input_text=pat, timeout=120)
    ref = f"{IMAGE}@{digest}"
    run(["podman", "pull", ref], timeout=900)

    deployed_image_id = image_id(ref)
    if not deployed_image_id:
        raise RuntimeError("image ID hasil pull kosong")
    log(f"pull terverifikasi, image id: {deployed_image_id[:19]}")

    run(["podman", "tag", ref, LOCAL_TAG], timeout=60)
    run(["systemctl", "--user", "restart", UNIT], timeout=120)

    ok = False
    for _ in range(HEALTH_RETRIES):
        time.sleep(3)
        try:
            if healthy():
                ok = True
                break
        except Exception:
            pass
    if not ok:
        raise RuntimeError("health check gagal sesudah restart")

    (STATE_DIR / f"{STATE_PREFIX}.digest").write_text(digest + "\n")
    (STATE_DIR / f"{STATE_PREFIX}.imageid").write_text(deployed_image_id + "\n")
    log("deploy sukses")
except Exception as error:
    log(f"GAGAL: {error}")
    if prev_image_id:
        log(f"rollback ke image sebelumnya {prev_image_id[:19]}")
        try:
            run(["podman", "tag", prev_image_id, LOCAL_TAG], timeout=60)
            run(["systemctl", "--user", "restart", UNIT], timeout=120)
        except Exception as rollback_error:
            log(f"rollback juga gagal: {rollback_error}")
    sys.exit(1)
finally:
    lock.close()
