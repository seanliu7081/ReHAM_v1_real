"""Offline fingerprints of the detector that actually supplied a segmentation."""
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path

from reham.agent.policy import source_digest

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CKPT = Path(os.environ.get("REHAM_SAM3_CHECKPOINT")
                    or ROOT / "artifacts/models/sam3.1_multiplex.pt").expanduser()
SAM_PACKAGE = ROOT / "third_party/sam3/sam3"
BPE = "assets/bpe_simple_vocab_16e6.txt.gz"
DEFAULT_THRESHOLD = .2


def _stamp(f):
    st = os.fstat(f.fileno())
    return st.st_size, st.st_mtime_ns, st.st_ctime_ns


@contextmanager
def detector_input(checkpoint, package, threshold=DEFAULT_THRESHOLD):
    """Fingerprint the same open descriptor used by torch.load, including overrides."""
    with Path(checkpoint).open("rb") as f:
        before = _stamp(f)
        digest = sha256()
        for block in iter(lambda: f.read(8 << 20), b""):
            digest.update(block)
        f.seek(0)
        assets = dict(checkpoint_sha256=digest.hexdigest(), checkpoint_bytes=before[0],
                      tokenizer_sha256=sha256((package / BPE).read_bytes()).hexdigest(),
                      detector_source_sha256=source_digest(package), confidence_threshold=threshold)
        yield f, assets
        if _stamp(f) != before:
            raise ValueError("detector checkpoint changed during loading")
