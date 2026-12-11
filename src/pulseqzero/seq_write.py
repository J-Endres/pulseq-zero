"""Write a pulseq-zero sequence to a Pulseq 1.5 ``.seq`` file, without PyPulseq.

The legacy path, ``seq.to_pypulseq().write()``, rebuilds the whole sequence in
PyPulseq: every event of every block becomes a PyPulseq ``SimpleNamespace``,
RF pulses and gradients regenerate and recompress their waveforms, each
``add_block`` runs the gradient continuity checks, and ``write`` deep-copies
the sequence to remove the duplicates that rounding creates. For a 3D scan
most of these events are identical copies of a few dozen distinct ones.

This exporter walks the blocks once. Each event is reduced to a cheap,
hashable key of its (rastered) parameters; only the first event with a given
key is turned into library data - for RF pulses and arbitrary or extended
gradients still through PyPulseq, so the waveforms are the very same samples -
and every repetition is a dictionary lookup. Rows are rounded the way
``Sequence.remove_duplicates()`` rounds them *before* they are inserted, so
the libraries come out deduplicated and numbered exactly as PyPulseq numbers
them, and the file is byte-identical to the legacy one.

What is not done here: PyPulseq's ``check_timing()`` and the gradient
continuity checks of ``add_block``. Use ``seq.check_timing()`` for those.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from pypulseq.compress_shape import compress_shape
from pypulseq.supported_labels_rf_use import get_supported_labels, get_supported_rf_uses

from .events import (
    Adc, ArbitraryGrad, Delay, ExtTrapGrad, Label, RfPulse, SoftDelay, TrapGrad,
)
from .wrapper import _n

if TYPE_CHECKING:
    from .wrapper.sequence import Sequence


# Significant digits (>0) or decimals (<=0, negated) that
# ``Sequence.remove_duplicates()`` rounds each library row to
_GRAD_TRAP_DIGITS = (6, -6, -6, -6, -6)
_GRAD_ARB_DIGITS = (6, -6, -6, -6, -6, -6)
_RF_DIGITS = (6, 0, 0, 0, 6, 6, 6, 6, 6, 6)
_ADC_DIGITS = (0, -9, -6, 6, 6, 6, 6, 6, 6)
_SHAPE_DIGITS = 9

_CHANNEL = {"x": 0, "y": 1, "z": 2}
_RF_USES = ("excitation", "refocusing", "inversion", "saturation", "preparation")


def _f(x) -> float:
    """A plain float from a float, int, numpy scalar or one-element tensor."""
    return x if type(x) is float else float(x)


def _r(x: float, raster: float) -> float:
    """Ceil to the raster - the scalar case of ``wrapper._r``, numpy-free."""
    return math.ceil(round(x / raster * 1e4) / 1e4) * raster


def _round_row(data, digits) -> tuple:
    """``EventLibrary.remove_duplicates.round_data``"""
    return tuple(
        round(d, dig - math.ceil(math.log10(abs(d) + 1e-12)) if dig > 0 else -dig)
        for d, dig in zip(data, digits, strict=False)
    )


def _round_shape(data: np.ndarray) -> np.ndarray:
    """``EventLibrary.remove_duplicates.round_data_numpy``"""
    mags = 10 ** (_SHAPE_DIGITS - (np.ceil(np.log10(abs(data) + 1e-12))))
    return np.round(data * mags) / mags


class _Library:
    """Insertion-ordered library of unique rows, ids starting at 1."""

    __slots__ = ("ids", "rows", "types")

    def __init__(self):
        self.ids: dict = {}
        self.rows: list = []
        self.types: list = []

    def find_or_insert(self, row, key=None, typ: str = "") -> int:
        key = row if key is None else key
        idx = self.ids.get(key)
        if idx is None:
            self.rows.append(row)
            self.types.append(typ)
            idx = self.ids[key] = len(self.rows)
        return idx

    def find(self, key) -> int | None:
        return self.ids.get(key)

    def __len__(self):
        return len(self.rows)


class _Exporter:
    def __init__(self, seq: Sequence):
        self.seq = seq
        self.system = system = seq.system
        self.grad_raster = system.grad_raster_time
        self.rf_raster = system.rf_raster_time
        self.adc_raster = system.adc_raster_time
        self.block_raster = system.block_duration_raster
        self.max_slew_step = system.max_slew * system.grad_raster_time

        self.shapes = _Library()
        self.rf = _Library()
        self.grad = _Library()
        self.adc = _Library()
        self.ext = _Library()
        self.trigger = _Library()
        self.label_set = _Library()
        self.label_inc = _Library()
        self.soft_delay = _Library()
        self.ext_type_ids: dict[str, int] = {}
        self.soft_delay_hints: dict[str, int] = {}

        # memoization: event key -> (library id, contribution to block duration)
        self.memo_trap: dict = {}
        self.memo_grad: dict = {}
        self.memo_arrays: dict = {}
        self.memo_rf_shape: dict = {}
        self.memo_rf: dict = {}
        self.memo_adc: dict = {}
        self.labels = get_supported_labels()

        self.block_rows: list[tuple] = []
        self.block_durations: list[float] = []

    # ---------------------------------------------------------------- helpers

    def ext_type_id(self, name: str) -> int:
        tid = self.ext_type_ids.get(name)
        if tid is None:
            tid = self.ext_type_ids[name] = len(self.ext_type_ids) + 1
        return tid

    def register_shape(self, waveform: np.ndarray) -> int:
        c = compress_shape(np.asarray(waveform, dtype=np.float64))
        data = _round_shape(np.concatenate(([c.num_samples], c.data)))
        return self.shapes.find_or_insert(data, data.tobytes())

    # ----------------------------------------------------------------- events

    def trap(self, ev: TrapGrad) -> tuple[int, float]:
        # memo on the raw values first: rastering is only needed on a miss
        raw = (_f(ev.amplitude), _f(ev.rise_time), _f(ev.flat_time), _f(ev.fall_time), _f(ev.delay))
        hit = self.memo_trap.get(raw)
        if hit is not None:
            return hit
        gr = self.grad_raster
        amp, rise, flat, fall, delay = raw
        rise, flat, fall, delay = _r(rise, gr), _r(flat, gr), _r(fall, gr), _r(delay, gr)
        # make_trapezoid(): ``rise_time = rise_time or fall_time``
        rise, fall = rise or fall, fall or rise
        if rise == 0:  # pypulseq would compute the shortest ramp itself
            hit = self.pp_grad(ev.to_pulseq(self.system))
        else:
            row = _round_row((amp, rise, flat, fall, delay), _GRAD_TRAP_DIGITS)
            hit = self.grad.find_or_insert(row, typ="t"), delay + rise + flat + fall
        self.memo_trap[raw] = hit
        return hit

    def pp_grad(self, g) -> tuple[int, float]:
        """``register_grad_event`` and the duration from ``set_block`` for a
        PyPulseq gradient."""
        if g.type == "trap":
            row = _round_row(
                (g.amplitude, g.rise_time, g.flat_time, g.fall_time, g.delay), _GRAD_TRAP_DIGITS)
            dur = g.delay + g.rise_time + g.flat_time + g.fall_time
            return self.grad.find_or_insert(row, typ="t"), dur

        amplitude = np.max(np.abs(g.waveform))
        if amplitude > 0:
            fnz = g.waveform[np.nonzero(g.waveform)[0][0]]
            amplitude *= np.sign(fnz) if fnz != 0 else 1
        shape = self.register_shape(g.waveform / amplitude if amplitude != 0 else g.waveform)
        c_time = compress_shape(g.tt / self.grad_raster)
        if len(c_time.data) == 4 and np.allclose(c_time.data, [0.5, 1, 1, c_time.num_samples - 3]):
            time_shape = 0
        elif len(c_time.data) == 3 and np.allclose(c_time.data, [0.5, 0.5, c_time.num_samples - 2]):
            time_shape = -1
        else:
            time_shape = self.register_shape(g.tt / self.grad_raster)
        row = _round_row((amplitude, g.first, g.last, shape, time_shape, g.delay), _GRAD_ARB_DIGITS)
        gr = self.grad_raster
        dur = g.delay + math.ceil(g.tt[-1] / gr - 1e-10) * gr
        return self.grad.find_or_insert(row, typ="g"), dur

    def array_key(self, x) -> bytes:
        """Content of a waveform array. add_block() copies events shallowly,
        so repetitions of one event share the array object: look it up by
        identity first (all arrays stay alive while the sequence is written)."""
        hit = self.memo_arrays.get(id(x))
        if hit is None or hit[0] is not x:
            hit = self.memo_arrays[id(x)] = (x, np.asarray(_n(x), dtype=np.float64).tobytes())
        return hit[1]

    def arb_grad(self, ev: ArbitraryGrad | ExtTrapGrad) -> tuple[int, float]:
        if type(ev) is ExtTrapGrad:
            key = (1, self.array_key(ev.waveform), self.array_key(ev._times))
        else:
            key = (2, self.array_key(ev.waveform), _f(ev.delay), _f(ev.first),
                   _f(ev.last), ev.oversampling)
        hit = self.memo_grad.get(key)
        if hit is None:
            hit = self.memo_grad[key] = self.pp_grad(ev.to_pulseq(self.system))
        return hit

    def rf_pulse(self, ev: RfPulse) -> tuple[int, float]:
        fo, po = _f(ev.freq_offset), _f(ev.phase_offset)
        raw = (ev.waveform, _f(ev.flip_angle), _f(ev.delay), _f(ev.shape_dur), ev.use,
               _f(ev.freq_ppm), _f(ev.phase_ppm), fo, po)
        hit = self.memo_rf.get(raw)
        if hit is not None:
            return hit
        rr = self.rf_raster
        shape_key = raw[:2] + (_r(raw[2], rr), _r(raw[3], rr)) + raw[4:7]

        shape = self.memo_rf_shape.get(shape_key)
        if shape is None:
            # The offsets only end up in the library row, not in the samples
            shape = self.memo_rf_shape[shape_key] = self.pp_rf_shape(ev.to_pulseq(self.system))
        amplitude, mag_id, phase_id, time_id, center, delay, f_ppm, p_ppm, use, dur = shape
        row = _round_row(
            (amplitude, mag_id, phase_id, time_id, center, delay, f_ppm, p_ppm, fo, po), _RF_DIGITS)
        # the library key ignores `use`, like PyPulseq's
        hit = self.rf.find_or_insert(row, typ=use), dur
        self.memo_rf[raw] = hit
        return hit

    def pp_rf_shape(self, rf) -> tuple:
        """The offset-independent part of ``register_rf_event``."""
        mag = np.abs(rf.signal)
        amplitude = np.max(mag)
        mag /= amplitude
        mag[np.isnan(mag)] = 0
        phase = np.angle(rf.signal)
        phase[phase < 0] += 2 * np.pi
        phase /= 2 * np.pi
        mag_id = self.register_shape(mag)
        phase_id = self.register_shape(phase)
        if (np.floor(rf.t / self.rf_raster) == np.arange(len(rf.t))).all():
            time_id = 0
        else:
            time_id = self.register_shape(rf.t / self.rf_raster)
        use = rf.use[0] if rf.use in _RF_USES else "u"
        dur = rf.shape_dur + rf.delay + rf.ringdown_time
        return (amplitude, mag_id, phase_id, time_id, rf.center, rf.delay,
                rf.freq_ppm, rf.phase_ppm, use, dur)

    def adc_event(self, ev: Adc) -> tuple[int, float]:
        raw = (
            ev.num_samples, _f(ev.dwell), _f(ev.delay),
            _f(ev.freq_offset), _f(ev.phase_offset), _f(ev.freq_ppm), _f(ev.phase_ppm),
        )
        hit = self.memo_adc.get(raw)
        if hit is not None:
            return hit
        num, dwell, delay, fo, po, f_ppm, p_ppm = raw
        dwell, delay = _r(dwell, self.adc_raster), _r(delay, self.rf_raster)
        dead = self.system.adc_dead_time
        delay = max(delay, dead)
        row = _round_row((num, dwell, delay, f_ppm, p_ppm, fo, po, 0, dead), _ADC_DIGITS)
        hit = self.adc.find_or_insert(row), delay + num * dwell + dead
        self.memo_adc[raw] = hit
        return hit

    def soft_delay_event(self, ev: SoftDelay) -> int:
        num_id = ev.numID
        assigned = self.soft_delay_hints.get(ev.hint)
        if assigned is not None:
            if num_id is not None and num_id != assigned:
                raise ValueError(
                    f"Soft delay hint '{ev.hint}' is already assigned to numID {assigned}. "
                    f"Cannot use numID {num_id}.")
            num_id = assigned
        else:
            if num_id is None:
                num_id = max([-1, *self.soft_delay_hints.values()]) + 1
            elif num_id in self.soft_delay_hints.values():
                raise ValueError(f"numID {num_id} is already used by another soft delay")
            self.soft_delay_hints[ev.hint] = num_id
        return self.soft_delay.find_or_insert((num_id, float(ev.offset), float(ev.factor), ev.hint))

    # ----------------------------------------------------------------- blocks

    def add_block(self, block):
        rf = gx = adc = 0
        g = [0, 0, 0]
        duration = 0.0
        extensions = None
        for ev in block:
            t = type(ev)
            if t is TrapGrad:
                gid, dur = self.trap(ev)
                g[_CHANNEL[ev.channel]] = gid
            elif t is RfPulse:
                rf, dur = self.rf_pulse(ev)
            elif t is Adc:
                adc, dur = self.adc_event(ev)
            elif t is ExtTrapGrad or t is ArbitraryGrad:
                gid, dur = self.arb_grad(ev)
                g[_CHANNEL[ev.channel]] = gid
            elif t is Delay:
                pp_ev = ev._pp_event
                if pp_ev.type == "delay":
                    dur = pp_ev.delay
                else:  # trigger or digital output
                    event_type = ["output", "trigger"].index(pp_ev.type)
                    channels = ["osc0", "osc1", "ext1"] if event_type == 0 else ["physio1", "physio2"]
                    ref = self.trigger.find_or_insert((
                        event_type + 1, channels.index(pp_ev.channel) + 1,
                        pp_ev.delay, pp_ev.duration))
                    extensions = extensions or []
                    extensions.append((self.ext_type_id("TRIGGERS"), ref))
                    dur = pp_ev.delay + pp_ev.duration
            elif t is Label:
                label_id = self.labels.index(ev.label) + 1
                if ev.inc:
                    ref = self.label_inc.find_or_insert((ev.value, label_id))
                    tid = self.ext_type_id("LABELINC")
                else:
                    ref = self.label_set.find_or_insert((ev.value, label_id))
                    tid = self.ext_type_id("LABELSET")
                extensions = extensions or []
                extensions.append((tid, ref))
                continue
            elif t is SoftDelay:
                ref = self.soft_delay_event(ev)
                extensions = extensions or []
                extensions.append((self.ext_type_id("DELAYS"), ref))
                dur = _f(ev.default_duration)
            else:
                raise ValueError(f"Unknown event type {t.__name__}")
            if dur > duration:
                duration = dur

        ext = 0
        if extensions:
            # set_block(): the list is sorted by ref and linked from the end
            extensions.sort(key=lambda e: e[1])
            for tid, ref in extensions:
                ext = self.ext.find_or_insert((tid, ref, ext))

        self.block_rows.append((rf, g[0], g[1], g[2], adc, ext))
        self.block_durations.append(float(duration))

    # ------------------------------------------------------------------ write

    def definitions(self) -> dict:
        defs = {
            "AdcRasterTime": self.adc_raster,
            "BlockDurationRaster": self.block_raster,
            "GradientRasterTime": self.grad_raster,
            "RadiofrequencyRasterTime": self.rf_raster,
        }
        for key, value in self.seq.definitions.items():
            defs[key] = value if isinstance(value, str) else _n(value)
        defs["TotalDuration"] = sum(self.block_durations)
        return defs

    def render(self) -> str:
        out = []
        w = out.append
        seq = self.seq
        w("# Pulseq sequence file\n# Created by PyPulseq\n\n")
        w(f"[VERSION]\nmajor {seq.version_major}\nminor {seq.version_minor}\n"
          f"revision {seq.version_revision}\n\n")

        defs = self.definitions()
        w("[DEFINITIONS]\n")
        for key in sorted(defs):
            value = defs[key]
            w(f"{key} ")
            if isinstance(value, str):
                w(value + " ")
            elif isinstance(value, (int, float)):
                w(f"{value:0.9g} ")
            elif isinstance(value, (list, tuple, np.ndarray)):
                for v in value:
                    w(f"{v:0.9g} " if isinstance(v, (int, float)) else f"{v} ")
            else:
                raise RuntimeError("Unsupported definition")
            w("\n")
        w("\n")

        w("# Format of blocks:\n# NUM DUR RF  GX  GY  GZ  ADC  EXT\n[BLOCKS]\n")
        width = len(str(len(self.block_rows)))
        d = np.asarray(self.block_durations) / self.block_raster
        d_rounded = np.round(d)  # half to even, like round() in PyPulseq
        assert np.all(np.abs(d_rounded - d) < 1e-6), "block duration not on the block raster"
        fmt = f"%{width}d %3d %3d %3d %3d %3d %2d %2d\n"
        lines = [fmt % (i, dur, *row) for i, (row, dur)
                 in enumerate(zip(self.block_rows, d_rounded.astype(np.int64).tolist()), start=1)]
        w("".join(lines))
        w("\n")

        if self.rf:
            w("# Format of RF events:\n"
              "# id ampl. mag_id phase_id time_shape_id center delay freqPPm phasePPM freq phase use\n"
              "# ..   Hz      ..       ..            ..     us    us     ppm  rad/MHz   Hz   rad  ..\n"
              f'# Field "use" is the initial of: {" ".join(get_supported_rf_uses()).strip()}\n'
              "[RF]\n")
            rr = self.rf_raster
            for k, (d, use) in enumerate(zip(self.rf.rows, self.rf.types), start=1):
                delay = round(d[5] / rr) * rr * 1e6
                w(f"{k:.0f} {d[0]:12g} {d[1]:.0f} {d[2]:.0f} {d[3]:.0f} {d[4] * 1e6:g} {delay:g} "
                  f"{d[6]:g} {d[7]:g} {d[8]:g} {d[9]:g} {use:s}\n")
            w("\n")

        types = self.grad.types
        if "g" in types:
            w("# Format of arbitrary gradients:\n"
              "#   time_shape_id of 0 means default timing (stepping with grad_raster starting at 1/2 of grad_raster)\n"
              "# id amplitude first last amp_shape_id time_shape_id delay\n"
              "# ..      Hz/m  Hz/m Hz/m        ..         ..          us\n"
              "[GRADIENTS]\n")
            for k, (d, t) in enumerate(zip(self.grad.rows, types), start=1):
                if t == "g":
                    w(f"{k:.0f} {d[0]:12g} {d[1]:12g} {d[2]:12g} {d[3]:.0f} {d[4]:.0f} "
                      f"{round(d[5] * 1e6):.0f}\n")
            w("\n")
        if "t" in types:
            w("# Format of trapezoid gradients:\n# id amplitude rise flat fall delay\n"
              "# ..      Hz/m   us   us   us    us\n[TRAP]\n")
            for k, (d, t) in enumerate(zip(self.grad.rows, types), start=1):
                if t == "t":
                    # np.round: half to even, like PyPulseq
                    w(f"{k:2.0f} {d[0]:12g} {round(1e6 * d[1]):3.0f} {round(1e6 * d[2]):4.0f} "
                      f"{round(1e6 * d[3]):3.0f} {round(1e6 * d[4]):3.0f}\n")
            w("\n")

        if self.adc:
            w("# Format of ADC events:\n# id num dwell delay freqPPM phasePPM freq phase phase_id\n"
              "# ..  ..    ns    us     ppm  rad/MHz   Hz   rad       ..\n[ADC]\n")
            for k, d in enumerate(self.adc.rows, start=1):
                w(f"{k:.0f} {d[0]:.0f} {d[1] * 1e9:.0f} {d[2] * 1e6:.0f} {d[3]:g} {d[4]:g} "
                  f"{d[5]:g} {d[6]:g} {d[7]:.0f}\n")
            w("\n")

        if self.ext:
            w("# Format of extension lists:\n# id type ref next_id\n# next_id of 0 terminates the list\n"
              "# Extension list is followed by extension specifications\n[EXTENSIONS]\n")
            for k, d in enumerate(self.ext.rows, start=1):
                w(f"{k} {d[0]} {d[1]} {d[2]}\n")
            w("\n")

        if self.trigger:
            w("# Extension specification for digital output and input triggers:\n"
              "# id type channel delay (us) duration (us)\n"
              f"extension TRIGGERS {self.ext_type_ids['TRIGGERS']}\n")
            for k, d in enumerate(self.trigger.rows, start=1):
                d = np.round(np.asarray(d, dtype=float) * np.array([1, 1, 1e6, 1e6]))
                w(f"{k:.0f} {d[0]:.0f} {d[1]:.0f} {d[2]:.0f} {d[3]:.0f}\n")
            w("\n")

        for lib, name in ((self.label_set, "LABELSET"), (self.label_inc, "LABELINC")):
            if lib:
                w("# Extension specification for setting labels:\n# id set labelstring\n"
                  f"extension {name} {self.ext_type_ids[name]}\n")
                for k, (value, label_id) in enumerate(lib.rows, start=1):
                    w(f"{k:.0f} {value:.0f} {self.labels[label_id - 1]}\n")
                w("\n")

        if self.soft_delay:
            w("# Extension specification for soft delays:\n# id num offset factor hint\n"
              "# ..  ..     us     ..   ..\n"
              f"extension DELAYS {self.ext_type_ids['DELAYS']}\n")
            for k, d in enumerate(self.soft_delay.rows, start=1):
                w(f"{k:.0f} {d[0]:.0f} {np.round(d[1] * 1e6):.0f} {d[2]:.0f} {d[3]}\n")
            w("\n")

        if self.shapes:
            w("# Sequence Shapes\n[SHAPES]\n\n")
            for k, data in enumerate(self.shapes.rows, start=1):
                w(f"shape_id {k:.0f}\nnum_samples {data[0]:.0f}\n")
                w("".join([f"{v:.9g}\n" for v in data[1:].tolist()]))
                w("\n")

        return "".join(out)


def write(seq: Sequence, file_name, create_signature: bool = True) -> str | None:
    """Write `seq` as a Pulseq 1.5 ``.seq`` file; returns the md5 signature
    if `create_signature`. The result is identical to what
    ``seq.to_pypulseq().write(file_name, check_timing=False)`` writes."""
    file_name = Path(file_name)
    if file_name.suffix != ".seq":
        file_name = file_name.with_suffix(file_name.suffix + ".seq")

    exporter = _Exporter(seq)
    for block in seq.blocks:
        exporter.add_block(block)
    text = exporter.render()

    md5 = None
    if create_signature:
        md5 = hashlib.md5(text.encode("utf-8")).hexdigest()
        text += (
            "\n[SIGNATURE]\n"
            "# This is the hash of the Pulseq file, calculated right before the [SIGNATURE] section was added\n"
            "# It can be reproduced/verified with md5sum if the file trimmed to the position right above [SIGNATURE]\n"
            "# The new line character preceding [SIGNATURE] BELONGS to the signature (and needs to be stripped away for "
            "recalculating/verification)\n"
            "Type md5\n"
            f"Hash {md5}\n"
        )
    with open(file_name, "w") as f:
        f.write(text)
    return md5
