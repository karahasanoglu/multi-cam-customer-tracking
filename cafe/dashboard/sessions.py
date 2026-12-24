"""Kaydedilmiş oturumların listesi ve açılışta temizlenmesi."""
import json
import re
import shutil

from cafe import config

ROOT = config.OUT_DIR / "dashboard" / "sessions"


def clear(root=None):
    """Önceki açılıştan kalan oturumları ve yarım kalmış kayıtları siler; adı oturum adına uymayana dokunmaz. Dönüş:
    sayı."""
    root = root or ROOT
    old = [d for d in root.iterdir() if d.is_dir() and re.match(r"\d{8}_\d{6}_|\.[a-z0-9_]{8}$", d.name)] if root.is_dir() else []
    for d in old:
        shutil.rmtree(d, ignore_errors=True)
    return len(old)


def listing(root=None):
    """Kayıtlı oturumların özetleri, en yenisi önce."""
    root = root or ROOT
    out = []
    for f in root.glob("[0-9]*/meta.json") if root.is_dir() else ():
        try:
            out.append({**json.loads(f.read_text(encoding="utf-8")), "base": f"sessions/{f.parent.name}/"})
        except (OSError, ValueError):
            continue
    return sorted(out, key=lambda m: -m["started"])
