"""Bir sekansın kalibrasyonunu ve bölgelerini, kameraların yalnız döndüğü başka bir sekansa taşır."""
import argparse

from cafe.tools.shared.transfer import transfer


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seq", required=True, help="hedef sekans")
    p.add_argument("--source", default="E_s01")
    a = p.parse_args()
    transfer(a.seq, a.source)
