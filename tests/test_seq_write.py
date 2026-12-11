"""pulseq-zero's own exporter (``pulseqzero.seq_write``) must write exactly
the file that the legacy path - building a PyPulseq sequence and letting
PyPulseq write it - writes, signature included."""

import pytest

import pulseqzero
from pulseqzero import seq_write

from sequences import ALL


@pytest.mark.parametrize("name", sorted(ALL))
def test_exporter_matches_pypulseq_writer(name, tmp_path):
    seq = ALL[name](pulseqzero)
    legacy = tmp_path / "legacy.seq"
    new = tmp_path / "new.seq"
    sig_legacy = seq.write(str(legacy), legacy=True)
    sig_new = seq_write.write(seq, new)
    assert new.read_text() == legacy.read_text()
    assert sig_new == sig_legacy


def test_write_uses_exporter(tmp_path, monkeypatch):
    seq = ALL["gre"](pulseqzero)
    monkeypatch.setattr(type(seq), "to_pypulseq", lambda self: pytest.fail("legacy path used"))
    seq.write(str(tmp_path / "gre.seq"))
