"""Atomic Triton cache writes in an episode's device-scoped process."""
import os
from pathlib import Path
import tempfile

from triton.runtime.cache import FileCacheManager


class EpisodeCacheManager(FileCacheManager):
    def put(self, data, filename, binary=True):
        # The episode device scope permits rename inside a directory. Publish
        # from a unique sibling so racing processes only ever see complete files.
        destination = Path(self.cache_dir, filename)
        mode = "wb" if isinstance(data, bytes) else "w"
        with tempfile.NamedTemporaryFile(mode=mode, dir=destination.parent, delete=False) as tmp:
            temporary = Path(tmp.name)
            try:
                tmp.write(data if mode == "wb" else str(data))
                tmp.close()
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
        return str(destination)
