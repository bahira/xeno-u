#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Minimal measurement runner for xeno-u.

Loads Qwen/Qwen2.5-0.5B-Instruct from the local HF cache (offline), greedily
generates N_TOKENS on a short prompt, and at EVERY decoding step computes the
lm_head argmax twice:

  * dense  : the model's own float32 logits (argmax over lm_head output)
  * pruned : the exact spectral 32D 3-tier pruning from the reference C
             (xeno_spectral_lmhead.c), called through a DLL built from that
             same C file, unmodified (only its main() renamed).

The pruned path is never allowed to fall back to dense: it must reproduce the
dense argmax or the step is recorded as a FAILURE and the process exits != 0.

Run (from the repo root, offline):
  python docs\\xeno_runner.py

Everything it writes goes to ...\\Temp\\opencode\\runner\\ (script log, DLL).
No file in the repository is modified.
"""

import ctypes
import os
import statistics
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---- fixed local inputs (no downloads) --------------------------------------
MODEL_DIR = (
    r"C:\Users\Yuri\.cache\huggingface\hub"
    r"\models--Qwen--Qwen2.5-0.5B-Instruct"
    r"\snapshots\7ae557604adf67be50417f59c2c2f167def9a775"
)
LM_HEAD_F32 = r"C:\Users\Yuri\AppData\Local\Temp\opencode\xeno-weights\lm_head.f32"
DLL_PATH = r"C:\Users\Yuri\AppData\Local\Temp\opencode\runner\xeno_lmhead.dll"
OUT_DIR = r"C:\Users\Yuri\AppData\Local\Temp\opencode\runner"
LOG_PATH = os.path.join(OUT_DIR, "xeno_runner.log")

PROMPT = sys.argv[1] if len(sys.argv) > 1 else "The capital of France is"
N_TOKENS = int(sys.argv[2]) if len(sys.argv) > 2 else 30

# ---- logging ----------------------------------------------------------------
_log_file = None


def log(msg=""):
    print(msg, flush=True)
    if _log_file is not None:
        _log_file.write(msg + "\n")
        _log_file.flush()


# ---- ctypes binding to the reference C --------------------------------------
def load_lib(path):
    if not os.path.isfile(path):
        raise RuntimeError("missing DLL: %s (build it from xeno_spectral_lmhead.c)" % path)
    lib = ctypes.CDLL(path)
    fptr = ctypes.POINTER(ctypes.c_float)
    lib.xeno_build.argtypes = [fptr, ctypes.c_uint32, ctypes.c_uint32,
                               ctypes.POINTER(ctypes.c_void_p)]
    lib.xeno_build.restype = ctypes.c_int
    lib.xeno_dense.argtypes = [ctypes.c_void_p, fptr, ctypes.POINTER(ctypes.c_float)]
    lib.xeno_dense.restype = ctypes.c_uint32
    lib.xeno_spectral.argtypes = [ctypes.c_void_p, fptr,
                                  ctypes.POINTER(ctypes.c_float),
                                  ctypes.POINTER(ctypes.c_uint64)]
    lib.xeno_spectral.restype = ctypes.c_uint32
    lib.xeno_free.argtypes = [ctypes.c_void_p]
    lib.xeno_vocab.argtypes = [ctypes.c_void_p]
    lib.xeno_vocab.restype = ctypes.c_uint32
    return lib


def fptr(arr):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def main():
    global _log_file
    os.makedirs(OUT_DIR, exist_ok=True)
    _log_file = open(LOG_PATH[:-4] + "_%s.log" % "".join(c for c in PROMPT if c.isalnum())[:24], "w", encoding="utf-8")

    log("=== xeno_runner : spectral lm_head pruning vs dense argmax ===")
    log("model   : %s" % MODEL_DIR)
    log("weights : %s" % LM_HEAD_F32)
    log("dll     : %s" % DLL_PATH)
    log("prompt  : %r" % PROMPT)
    log("tokens  : %d (greedy)" % N_TOKENS)
    log("")

    # ---- load the model from the local cache, offline -----------------------
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, local_files_only=True, torch_dtype=torch.float32
    )
    model.eval()

    V, D = model.lm_head.weight.shape
    log("loaded  : V=%d D=%d  dtype=%s" % (V, D, model.lm_head.weight.dtype))

    # ---- real lm_head weights, and proof they are the model's own -----------
    W_file = np.fromfile(LM_HEAD_F32, dtype=np.float32)
    if W_file.size != V * D:
        raise RuntimeError("lm_head.f32 has %d floats, expected %d" % (W_file.size, V * D))
    W_file = W_file.reshape(V, D)
    w_model = model.lm_head.weight.detach().cpu().float().numpy()
    maxdiff = float(np.abs(W_file - w_model).max())
    log("weights : max|lm_head.f32 - model.lm_head| = %.3e" % maxdiff)
    if maxdiff > 1e-5:
        log("WARNING : the dump differs from the model head; using the MODEL weights "
            "for the C index so dense and pruned see the same matrix.")
        W = np.ascontiguousarray(w_model)
    else:
        W = np.ascontiguousarray(W_file)

    # ---- build the C index once --------------------------------------------
    lib = load_lib(DLL_PATH)
    handle = ctypes.c_void_p()
    t0 = time.perf_counter()
    rc = lib.xeno_build(fptr(W), V, D, ctypes.byref(handle))
    build_s = time.perf_counter() - t0
    if rc != 0 or not handle.value:
        raise RuntimeError("xeno_build failed rc=%d" % rc)
    assert lib.xeno_vocab(handle) == V
    log("index   : built in %.1f s (C build, serial)" % build_s)
    log("")

    # ---- greedy decode, checking dense vs pruned at every step -------------
    ids = tok(PROMPT, return_tensors="pt").input_ids
    generated = []
    rows = []          # (step, dense_id, pruned_id, c_dense_id, ev, sp_ms, margin)
    mismatches = []
    header = "step  dense   pruned  c_dense  agree  rows_eval  eval%  margin   sp_ms"
    log(header)
    log("-" * len(header))

    try:
        for step in range(N_TOKENS):
            with torch.no_grad():
                out = model(ids, output_hidden_states=True)
            logits = out.logits[0, -1]
            h_last = out.hidden_states[-1][:, -1, :]

            # honesty check: h_last really is the lm_head input
            with torch.no_grad():
                manual = model.lm_head(h_last)[0]
                hd = float((manual - logits).abs().max())
            if hd > 1e-3:
                raise RuntimeError(
                    "hidden_states[-1] is not the lm_head input (max|d|=%.3e)" % hd)

            h = np.ascontiguousarray(h_last[0].float().numpy(), dtype=np.float32)
            top2 = torch.topk(logits, 2).values
            margin = float(top2[0] - top2[1])
            dense_id = int(torch.argmax(logits).item())

            sc = ctypes.c_float()
            ev = ctypes.c_uint64()
            t1 = time.perf_counter()
            pruned_id = int(lib.xeno_spectral(handle, fptr(h),
                                             ctypes.byref(sc), ctypes.byref(ev)))
            sp_ms = (time.perf_counter() - t1) * 1000.0
            csc = ctypes.c_float()
            c_dense_id = int(lib.xeno_dense(handle, fptr(h), ctypes.byref(csc)))

            agree = (dense_id == pruned_id)
            rows.append((step, dense_id, pruned_id, c_dense_id, int(ev.value), sp_ms, margin))
            if not agree:
                mismatches.append((step, dense_id, pruned_id, c_dense_id))
            log("%4d  %6d  %6d  %7d  %-5s  %9d  %5.2f  %7.4f  %6.2f" % (
                step, dense_id, pruned_id, c_dense_id,
                "YES" if agree else "NO", ev.value, 100.0 * ev.value / V, margin, sp_ms))

            generated.append(dense_id)
            ids = torch.cat([ids, torch.tensor([[dense_id]])], dim=1)
    finally:
        lib.xeno_free(handle)

    # ---- summary -----------------------------------------------------------
    text = tok.decode(generated, skip_special_tokens=True)
    n_ok = sum(1 for r in rows if r[1] == r[2])
    ev_pcts = [100.0 * r[4] / V for r in rows]
    sp_ms = [r[5] for r in rows]
    c_vs_p = sum(1 for r in rows if r[2] == r[3])
    pruning_exact = (c_vs_p == len(rows))
    end_to_end = (n_ok == len(rows))

    log("")
    log("=== results ===")
    log("generated text : %r" % text)
    log("argmax agreement (dense model vs pruned) : %d/%d" % (n_ok, len(rows)))
    log("argmax agreement (C dense INT8 vs pruned) : %d/%d" % (c_vs_p, len(rows)))
    log("rows evaluated : mean %.2f%%  min %.2f%%  max %.2f%%  (of V=%d)" % (
        statistics.mean(ev_pcts), min(ev_pcts), max(ev_pcts), V))
    log("spectral time  : median %.1f ms  [min %.1f, max %.1f] (wall, serial C)" % (
        statistics.median(sp_ms), min(sp_ms), max(sp_ms)))
    if mismatches:
        log("MISMATCHES (step, dense_model, pruned, c_dense): %s" % (mismatches,))
        for (s, dm, pr, cd) in mismatches:
            log("  step %d: model=%d pruned=%d c_dense=%d  -> %s" % (
                s, dm, pr, cd,
                "C dense also picks pruned: INT8 quantization, not a pruning miss"
                if cd == pr else "C DENSE DIFFERS FROM PRUNED: real pruning bug"))
    log("")
    log("PRUNING_EXACTNESS (pruned == C dense oracle) : %s"
        % ("PASS %d/%d" % (c_vs_p, len(rows)) if pruning_exact else "FAIL %d/%d" % (c_vs_p, len(rows))))
    log("END_TO_END (pruned == model float32 logits)  : %s"
        % ("PASS %d/%d" % (n_ok, len(rows)) if end_to_end else "MISMATCH %d/%d" % (n_ok, len(rows))))
    _log_file.close()

    # exit codes: 0 both pass, 2 pruning exact but float end-to-end differs
    # (INT8 quantization), 1 real pruning disagreement.
    if not pruning_exact:
        sys.exit(1)
    if not end_to_end:
        sys.exit(2)


if __name__ == "__main__":
    main()
