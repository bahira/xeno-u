#!/usr/bin/env python3
"""xeno - command line for the XENO codec and the exact spectral lm_head.

    xeno codec-check  weights.u16                  # compress + decompress + memcmp + ratio
    xeno codec-compress weights.u16 out.xeno       # raw compressed payload + offsets
    xeno lmhead W.f32 V D                         # dense vs exact spectral argmax, rows evaluated

The codec commands need libxeno_codec (built from xeno_cross.h with a 6-line driver),
the lmhead command needs libxeno_lmhead (xeno_spectral_lmhead.c behind a wrapper).
Build commands are printed by `xeno --build-help`.
"""
import argparse
import ctypes
import random
import struct
import sys
from pathlib import Path

BLK = 16384
BUILD_HELP = """\
# codec library (from the xeno repo's core/xeno_cross.h)
gcc -O3 -march=native -fopenmp -shared -fPIC -I <xeno>/core xeno_codec_cli.c -o libxeno_codec.{dll,so} -lm
# lm_head library (from this repo)
gcc -O3 -march=native -fopenmp -shared -fPIC -I . xeno_lmhead_wrap.c -o libxeno_lmhead.{dll,so} -lm
"""

P16 = ctypes.POINTER(ctypes.c_uint16)
P8 = ctypes.POINTER(ctypes.c_uint8)
PS = ctypes.POINTER(ctypes.c_size_t)
PF = ctypes.POINTER(ctypes.c_float)


def load_codec(path):
    lib = ctypes.CDLL(str(path))
    lib.xeno_compress_bf16.argtypes = [P16, ctypes.c_size_t, P8, PS]
    lib.xeno_compress_bf16.restype = ctypes.c_size_t
    lib.xeno_decompress_bf16.argtypes = [P8, PS, ctypes.c_size_t, P16]
    lib.xeno_decompress_bf16.restype = None
    return lib


def read_u16(path, f32):
    raw = Path(path).read_bytes()
    if not f32:
        arr = (ctypes.c_uint16 * (len(raw) // 2))()
        ctypes.memmove(arr, raw, len(raw) // 2 * 2)
        return arr
    n = len(raw) // 4
    arr = (ctypes.c_uint16 * n)()
    for i in range(n):
        arr[i] = struct.unpack_from("<I", raw, 4 * i)[0] >> 16      # bf16 = top 16 bits
    return arr


def run_codec(lib, w, n):
    nblk = (n + BLK - 1) // BLK
    buf = (ctypes.c_uint8 * (nblk * (8 + 4096 + BLK * 8) + 64))()
    offs = (ctypes.c_size_t * nblk)()
    total = lib.xeno_compress_bf16(w, n, buf, offs)
    rec = (ctypes.c_uint16 * n)()
    lib.xeno_decompress_bf16(buf, offs, n, rec)
    return bytes(buf[:total]), bytes(offs), rec


def cmd_codec_check(a):
    lib, w = load_codec(a.lib), read_u16(a.weights, a.f32)
    n = len(w)
    comp, offs, rec = run_codec(lib, w, n)
    exact = bytes(memoryview(w)) == bytes(memoryview(rec))
    print(f"{a.weights}: {n} weights | {len(comp)} bytes = {100.0 * len(comp) / (2 * n):.2f}% of bf16")
    print(f"roundtrip: {'bit-exact' if exact else 'MISMATCH'}")
    return 0 if exact else 2


def cmd_codec_compress(a):
    lib, w = load_codec(a.lib), read_u16(a.weights, a.f32)
    n = len(w)
    comp, offs, _ = run_codec(lib, w, n)
    Path(a.output).write_bytes(struct.pack("<Q", n) + offs + comp)
    print(f"{a.output}: n={n}, {len(comp)} bytes of payload ({100.0 * len(comp) / (2 * n):.2f}%)")


def cmd_lmhead(a):
    lib = ctypes.CDLL(str(a.lib))
    lib.xeno_build.argtypes = [PF, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
    lib.xeno_build.restype = ctypes.c_int
    lib.xeno_dense.argtypes = [ctypes.c_void_p, PF, PF]
    lib.xeno_dense.restype = ctypes.c_uint32
    lib.xeno_spectral.argtypes = [ctypes.c_void_p, PF, PF, ctypes.POINTER(ctypes.c_uint64)]
    lib.xeno_spectral.restype = ctypes.c_uint32
    lib.xeno_free.argtypes = [ctypes.c_void_p]
    V, D = a.vocab, a.dim
    w = (ctypes.c_float * (V * D)).from_buffer_copy(Path(a.weights).read_bytes()[: V * D * 4])
    h = ctypes.c_void_p()
    if lib.xeno_build(w, V, D, ctypes.byref(h)) != 0:
        sys.exit("xeno_build failed")
    rnd = random.Random(0)
    q = (ctypes.c_float * D)(*[rnd.uniform(-2, 2) for _ in range(D)])
    sc, ev = ctypes.c_float(), ctypes.c_uint64()
    dense = lib.xeno_dense(h, q, ctypes.byref(sc))
    spec = lib.xeno_spectral(h, q, ctypes.byref(sc), ctypes.byref(ev))
    lib.xeno_free(h)
    print(f"V={V} D={D} | dense argmax={dense} | spectral argmax={spec} | "
          f"rows evaluated={ev.value} ({100.0 * ev.value / V:.2f}%)")
    return 0 if dense == spec else 2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--build-help", action="store_true")
    sub = p.add_subparsers(dest="cmd")
    c = sub.add_parser("codec-check"); c.add_argument("weights")
    c.add_argument("--f32", action="store_true"); c.add_argument("--lib", default="libxeno_codec.dll")
    c.set_defaults(fn=cmd_codec_check)
    k = sub.add_parser("codec-compress"); k.add_argument("weights"); k.add_argument("output")
    k.add_argument("--f32", action="store_true"); k.add_argument("--lib", default="libxeno_codec.dll")
    k.set_defaults(fn=cmd_codec_compress)
    l = sub.add_parser("lmhead"); l.add_argument("weights"); l.add_argument("vocab", type=int)
    l.add_argument("dim", type=int); l.add_argument("--lib", default="libxeno_lmhead.dll")
    l.set_defaults(fn=cmd_lmhead)
    a = p.parse_args()
    if a.build_help or not getattr(a, "fn", None):
        print(BUILD_HELP)
        return 0
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
