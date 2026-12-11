"""Time writing large sequences to .seq: PyPulseq vs. pulseq-zero.

For every sequence and backend, a fresh process builds the sequence and writes
it. Three ways are compared:

* ``pypulseq``   - the script run against PyPulseq, ``seq.write()``
* ``pz-legacy``  - the script run against pulseq-zero, written the old way:
                   ``seq.to_pypulseq().write()``
* ``pz-python``  - pulseq-zero with the new exporter (``pulseqzero.seq_write``)

``write`` runs without ``check_timing`` everywhere, which the new exporters do
not do; the cost of PyPulseq's check is reported separately (``--check-timing``).
Files written by pz-legacy and the new exporters are compared byte by byte.

    uv run benchmarks/export/benchmark.py [--small] [--only gre3d,tse]
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent

FULL = {
    "gre3d": dict(Nx=256, Ny=192, Nz=96),
    "mprage": dict(N=(192, 192, 128)),
    "tse": dict(Nx=256, Ny=256, n_echo=16, n_slices=20),
}
SMALL = {
    "gre3d": dict(Nx=128, Ny=64, Nz=16),
    "mprage": dict(N=(64, 64, 32)),
    "tse": dict(Nx=128, Ny=128, n_echo=16, n_slices=4),
}

WORKER = r"""
import json, sys, time, warnings, importlib
warnings.simplefilter("ignore")
sys.path.insert(0, {here!r})
name, backend, kwargs, out, check = {name!r}, {backend!r}, {kwargs!r}, {out!r}, {check!r}
if backend == "pypulseq":
    import pypulseq as pp
else:
    import pulseqzero as pp
mod = importlib.import_module("seq_" + name)
t0 = time.perf_counter()
seq = mod.build(pp, **kwargs)
t1 = time.perf_counter()
if backend == "pypulseq":
    seq.write(out, check_timing=check)
elif backend == "pz-legacy":
    seq.to_pypulseq().write(out, check_timing=check)
elif backend == "pz-python":
    from pulseqzero import seq_write
    seq_write.write(seq, out)
t2 = time.perf_counter()
n = len(seq.blocks) if hasattr(seq, "blocks") else len(seq.block_events)
print(json.dumps(dict(build=t1 - t0, write=t2 - t1, blocks=n)))
"""


def run(name, backend, kwargs, out, check=False):
    code = WORKER.format(here=str(HERE), name=name, backend=backend, kwargs=kwargs,
                         out=str(out), check=check)
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if res.returncode != 0:
        return None, res.stderr.strip().splitlines()[-1]
    return json.loads(res.stdout.strip().splitlines()[-1]), None


def strip_signature(path):
    text = Path(path).read_text()
    return text[: text.find("[SIGNATURE]")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--only", default=None)
    parser.add_argument("--check-timing", action="store_true",
                        help="also time PyPulseq's write() with check_timing=True")
    parser.add_argument("--backends", default="pypulseq,pz-legacy,pz-python")
    args = parser.parse_args()
    sizes = SMALL if args.small else FULL
    names = args.only.split(",") if args.only else list(sizes)
    backends = args.backends.split(",")

    tmp = Path(tempfile.mkdtemp())
    print(f"{'sequence':8} {'backend':10} {'blocks':>7} {'build':>8} {'write':>8} {'total':>8}  file")
    for name in names:
        files = {}
        runs = [(b, False) for b in backends]
        if args.check_timing:
            runs.insert(1, ("pypulseq", True))
        for backend, check in runs:
            out = tmp / f"{name}_{backend}{'_ct' if check else ''}.seq"
            r, err = run(name, backend, sizes[name], out, check)
            label = backend + (" +ct" if check else "")
            if r is None:
                print(f"{name:8} {label:10} failed: {err}")
                continue
            files[backend] = out
            same = ""
            if backend.startswith("pz-") and backend != "pz-legacy" and "pz-legacy" in files:
                same = "identical to pz-legacy" if out.read_bytes() == files["pz-legacy"].read_bytes() \
                    else "DIFFERS from pz-legacy"
            elif backend == "pz-legacy" and "pypulseq" in files:
                same = "same as pypulseq" if strip_signature(out) == strip_signature(files["pypulseq"]) \
                    else "differs from pypulseq"
            print(f"{name:8} {label:10} {r['blocks']:7d} {r['build']:7.2f}s {r['write']:7.2f}s "
                  f"{r['build'] + r['write']:7.2f}s  {same}", flush=True)


if __name__ == "__main__":
    main()
