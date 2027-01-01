"""The F27 candidate uses the qualified versions of both attack tables."""
import hashlib
from pathlib import Path
from .mirror_attack25 import MirrorAttack25
from .light_prebuffer25 import LightPrebuffer25
from .running_heavy_bounds25 import HeavyBounds25


class MirrorBounds25(MirrorAttack25):
    def __init__(self):
        super().__init__()
        self.base_digest=self.digest
        self.light=LightPrebuffer25()
        self.heavy=HeavyBounds25(self.light.ph)
        self.digest=hashlib.sha256((self.base_digest+self.light.digest+self.heavy.digest).encode()
                                   +Path(__file__).read_bytes()).hexdigest()
