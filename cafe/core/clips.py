"""Dashboard kesitleri (clips.json) ve arayüzde görünen mekân / klip adları."""
import json
from pathlib import Path

from cafe import config

CLIPS = Path(__file__).with_name("clips.json")
TAG = "demo"
COUNTRY = "Korea"


def clips():
    return json.loads(CLIPS.read_text(encoding="utf-8"))["clips"]


def run_dir(clip):
    return config.OUT_DIR / "multicam" / "_".join([clip["seq"], *(f"cam{c:02d}" for c in clip["cams"]), TAG])


def venue_of(seq):
    return seq.split("_")[0]


def venue_name(venue):
    return f"{COUNTRY} · Cafe {venue}"


def clip_name(seq):
    same = [c["seq"] for c in clips() if venue_of(c["seq"]) == venue_of(seq)]
    return f"Clip {same.index(seq) + 1}" if seq in same else seq
