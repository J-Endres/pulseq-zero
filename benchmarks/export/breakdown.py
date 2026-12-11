"""Split py-spy samples (``py-spy record -f raw``) into the phases of writing.

The file name has to contain the mode: ``pypulseq``, ``legacy`` or ``new``.

Each collapsed stack is assigned to the first rule (most specific first) whose
frame pattern occurs in it, so the phases do not overlap and add up to 100 %.

    uv run benchmarks/export/breakdown.py profile.txt [more.txt ...]
"""

import re
import sys

# Phase rules per mode: (phase, regex on the ';'-joined stack), first match wins.
COMMON = [
    ("build: running the sequence script", r"build \(seq_"),
    ("startup: python / torch / pypulseq import", r"_find_and_load|<module> \(run\.py"),
]
RULES = {
    # native PyPulseq: events are created and registered while the script runs
    "pypulseq": [
        ("add_block: register_* (waveforms, compress_shape, libraries)", r"register_\w+_event \(pypulseq"),
        ("add_block: checks + bookkeeping", r"add_block \(pypulseq"),
        ("make_* / helpers: event creation", r"build \(seq_.*\((pypulseq|pulseqzero)/"),
        ("write: remove_duplicates (deepcopy, rounding)", r"remove_duplicates \(pypulseq"),
        ("write: format + file", r"write \(pypulseq"),
    ] + COMMON,
    # pulseq-zero, old exporter: seq.to_pypulseq().write()
    "legacy": [
        ("to_pypulseq: add_block: register_* (waveforms, compress_shape, libraries)", r"register_\w+_event \(pypulseq"),
        ("to_pypulseq: add_block: checks + bookkeeping", r"add_block \(pypulseq"),
        ("to_pypulseq: event.to_pulseq (rounding + PyPulseq make_*)", r"to_pulseq \(pulseqzero"),
        ("to_pypulseq: rest", r"to_pypulseq \(pulseqzero"),
        ("write: remove_duplicates (deepcopy, rounding)", r"remove_duplicates \(pypulseq"),
        ("write: format + file", r"write \(pypulseq"),
    ] + COMMON,
    # pulseq-zero, new exporter: pulseqzero.seq_write
    "new": [
        ("first occurrence of an event via PyPulseq (make_*, shapes)", r"seq_write.*(pp_rf_shape|pp_grad|to_pulseq) \("),
        ("events -> libraries (keys, lookup, rounding)", r"add_block \(pulseqzero/seq_write"),
        ("render text", r"render \(pulseqzero/seq_write"),
        ("md5 + file write", r"write \(pulseqzero/seq_write"),
    ] + COMMON,
}
RULES = {m: [(n, re.compile(rx)) for n, rx in r] for m, r in RULES.items()}


def breakdown(path, rate):
    mode = next(m for m in RULES if m in path.rsplit("/", 1)[-1])
    rules = RULES[mode]
    totals = {}
    for line in open(path):
        stack, _, count = line.rstrip("\n").rpartition(" ")
        if not count.isdigit():
            continue
        phase = next((name for name, rx in rules if rx.search(stack)), "other (GC, native, shutdown)")
        totals[phase] = totals.get(phase, 0) + int(count)
    return {k: v / rate for k, v in totals.items()}


def main():
    rate = 250  # py-spy -r
    for path in sys.argv[1:]:
        t = breakdown(path, rate)
        total = sum(t.values())
        print(f"\n{path}  ({total:.2f} s sampled)")
        for k, v in sorted(t.items(), key=lambda kv: -kv[1]):
            print(f"  {v:7.2f} s  {100 * v / total:5.1f} %  {k}")


if __name__ == "__main__":
    main()
