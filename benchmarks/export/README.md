# Export benchmark: writing large sequences to `.seq`

Three large sequences, each a function `build(pp, ...)` that runs against
`pypulseq` or `pulseqzero`:

| file | sequence | full size | blocks |
| --- | --- | --- | --- |
| `seq_gre3d.py` | 3D RF-spoiled GRE, slab sinc, labels | 256×192×96 | 92 256 |
| `seq_mprage.py` | 3D MPRAGE (PyPulseq example, sinc inversion) | 192×192×128 | 74 304 |
| `seq_tse.py` | multi-slice 2D TSE (PyPulseq example) | 256², 16 echoes, 20 slices | 23 800 |

`benchmark.py` times building and writing in a fresh process per run
(`results.txt`). `pz-python` is the new exporter `pulseqzero.seq_write`, and its
file is checked byte for byte against the legacy `to_pypulseq().write()`.

`profiles/*.svg` are py-spy flamegraphs (`py-spy record -r 250`) of the whole
run, startup included; `breakdown.py` splits the raw samples into phases
(`breakdown.txt`). Sampling slows the runs down, so the absolute seconds there
are higher than in `results.txt`.
