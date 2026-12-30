#!/usr/bin/env python3
"""
Standalone fail-closed verification suite for klu-frontal-avx512.
Checks MANIFEST.sha256, hygiene, Lean 4 proof (0 warnings, standard axioms only),
strict C11 compilation, zero-libm external symbol hygiene, and UBSan/ASan
differential LU residual tests.
"""
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.abspath(__file__))

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
REQUIRED_THEOREMS = [
    "KluFrontal.panel_slot_injective",
    "KluFrontal.panel_partition_covers",
    "KluFrontal.compiled_step_tape_exact",
    "KluFrontal.intra_panel_broadcast_sound",
    "KluFrontal.permuted_lu_solve_exact",
]
ALLOWED_SYMS = {
    "calloc", "free", "malloc", "realloc", "memcpy", "memset", "memmove", "qsort", "bzero",
    "__stack_chk_fail", "__stack_chk_guard", "___stack_chk_fail", "___stack_chk_guard",
    "___chkstk_darwin", "___memset_chk", "___memcpy_chk", "___memmove_chk",
    "__memset_chk", "__memcpy_chk", "__memmove_chk",
}


def fail(msg: str) -> None:
    print(f"[FAIL] {msg}", file=sys.stderr)
    sys.exit(1)


def check_manifest() -> None:
    mpath = os.path.join(ROOT, "MANIFEST.sha256")
    if not os.path.isfile(mpath):
        fail("Missing MANIFEST.sha256")
    count = 0
    with open(mpath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                fail(f"Malformed MANIFEST line: {line}")
            expected, rel = parts[0], parts[1].lstrip("*")
            fpath = os.path.join(ROOT, rel)
            if not os.path.isfile(fpath):
                fail(f"Missing manifest file: {rel}")
            h = hashlib.sha256(open(fpath, "rb").read()).hexdigest()
            if h != expected:
                fail(f"SHA-256 mismatch for {rel}: got {h}, expected {expected}")
            count += 1
    if count < 10:
        fail(f"Unexpectedly few manifest entries: {count}")
    print(f"[PASS] MANIFEST.sha256 ({count} files verified)")


def check_hygiene() -> None:
    banned_patterns = [
        (r"\b(sorry|admit|native_decide|ofReduceBool)\b", ["lean/KluFrontal.lean"]),
        (r"/Users/jared|/root/|rd-compute|135\.181\.|/opt/engine", [
            "README.md", "AUDIT.md", "include/klu_frontal.h", "src/klu_frontal.c",
            "tests/test_klu_frontal.c", "bench/zen4_klu_results.txt", "lean/KluFrontal.lean",
        ]),
    ]
    for pat, files in banned_patterns:
        rx = re.compile(pat)
        for rel in files:
            txt = open(os.path.join(ROOT, rel), "r", encoding="utf-8").read()
            if rx.search(txt):
                fail(f"Hygiene violation ({pat}) in {rel}")
    print("[PASS] Hygiene check")


def check_lean() -> None:
    lean_bin = shutil.which("lean") or os.path.expanduser("~/.elan/bin/lean")
    if not lean_bin or not os.path.isfile(lean_bin):
        fail("Lean 4 binary not found on PATH or ~/.elan/bin/lean")
    lfile = os.path.join(ROOT, "lean", "KluFrontal.lean")
    p = subprocess.run([lean_bin, lfile], capture_output=True, text=True)
    if p.returncode != 0:
        fail(f"Lean 4 failed:\n{p.stdout}\n{p.stderr}")
    if p.stderr.strip():
        fail(f"Lean 4 emitted stderr/warnings:\n{p.stderr}")
    if "warning:" in p.stdout:
        fail(f"Lean 4 emitted warnings:\n{p.stdout}")
    for thm in REQUIRED_THEOREMS:
        m_none = re.search(rf"'{re.escape(thm)}' does not depend on any axioms", p.stdout)
        m_ax = re.search(rf"'{re.escape(thm)}' depends on axioms: \[([^\]]*)\]", p.stdout)
        if not m_none and not m_ax:
            fail(f"Missing #print axioms output for {thm}")
        if m_ax:
            axs = {a.strip() for a in m_ax.group(1).split(",") if a.strip()}
            bad = axs - ALLOWED_AXIOMS
            if bad:
                fail(f"Disallowed axioms for {thm}: {bad}")
    print(f"[PASS] Lean 4 proof ({len(REQUIRED_THEOREMS)} headline theorems, 0 warnings, standard axioms only)")


def check_c11() -> None:
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        fail("No C compiler found")
    strict = [
        "-std=c11", "-ffp-contract=off",
        "-Wall", "-Wextra", "-Werror", "-pedantic",
        "-Wconversion", "-Wshadow", "-Wundef", "-Wstrict-prototypes",
    ]
    with tempfile.TemporaryDirectory() as td:
        obj = os.path.join(td, "klu_frontal.o")
        cmd_obj = [cc, *strict, "-O3", f"-I{os.path.join(ROOT, 'include')}",
                   "-c", os.path.join(ROOT, "src", "klu_frontal.c"), "-o", obj]
        p1 = subprocess.run(cmd_obj, capture_output=True, text=True)
        if p1.returncode != 0:
            fail(f"Strict C11 build failed:\n{p1.stderr}")

        nm = shutil.which("nm")
        if nm:
            p_nm = subprocess.run([nm, "-u", obj], capture_output=True, text=True)
            if p_nm.returncode == 0:
                for line in p_nm.stdout.splitlines():
                    toks = line.strip().split()
                    if not toks:
                        continue
                    raw = toks[-1]
                    sym = raw.lstrip("_")
                    if raw not in ALLOWED_SYMS and sym not in ALLOWED_SYMS and not raw.startswith("___"):
                        fail(f"Unexpected external symbol in klu_frontal.o: {raw}")

        tbin = os.path.join(td, "test_klu_frontal_ubsan")
        cmd_test = [
            cc, *strict, "-O2", "-g",
            "-fsanitize=undefined,address", "-fno-sanitize-recover=all",
            f"-I{os.path.join(ROOT, 'include')}",
            os.path.join(ROOT, "src", "klu_frontal.c"),
            os.path.join(ROOT, "tests", "test_klu_frontal.c"),
            "-o", tbin,
        ]
        p2 = subprocess.run(cmd_test, capture_output=True, text=True)
        if p2.returncode != 0:
            fail(f"UBSan/ASan test build failed:\n{p2.stderr}")
        p3 = subprocess.run([tbin], capture_output=True, text=True)
        if p3.returncode != 0:
            fail(f"UBSan/ASan tests failed:\n{p3.stdout}\n{p3.stderr}")
        print("[PASS] C11 strict build + UBSan/ASan differential LU tests")


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify klu-frontal-avx512 package.")
    ap.add_argument("--hygiene-only", action="store_true", help="Run manifest and hygiene checks only.")
    args = ap.parse_args()
    check_manifest()
    check_hygiene()
    if not args.hygiene_only:
        check_lean()
        check_c11()
    print("[ALL PASS] klu-frontal-avx512 verification succeeded.")


if __name__ == "__main__":
    main()
