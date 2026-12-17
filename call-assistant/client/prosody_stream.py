"""Per-channel, non-overlapping 3-second acoustic arousal windows."""
from collections import deque
from dataclasses import dataclass
import numpy as np
from pad_from_prosody_v4 import Baseline, extract, SR

@dataclass
class AcousticWindow:
    start: float
    end: float
    arousal: float | None
    features: dict

class ProsodyStream:
    def __init__(self, window=60, vad_mode=2):
        self.baseline = Baseline(window=window, adaptive=True)
        self.vad_mode = vad_mode
        self.buffer = np.empty(0, dtype=np.int16)
        self.samples = 0
        self.size = 3 * SR
        self.windows = deque()

    def feed(self, pcm):
        self.buffer = np.concatenate((self.buffer, np.asarray(pcm, dtype=np.int16)))
        result = []
        while len(self.buffer) >= self.size:
            frame = self.buffer[:self.size]
            self.buffer = self.buffer[self.size:]
            start = self.samples / SR
            self.samples += self.size
            end = self.samples / SR
            f = extract(frame.astype(np.float32)/32768, start=start, vad_mode=self.vad_mode)
            a, _ = self.baseline.process(end, f)
            w = AcousticWindow(start, end, a, f)
            self.windows.append(w)
            result.append(w)
            while self.windows and self.windows[0].end < end - 120:
                self.windows.popleft()
        return result

def add_prosody_args(p):
    p.add_argument('--prosody', action='store_true', help='Enable experimental acoustic A correction')
    p.add_argument('--prosody-weight', type=float, default=0.5)
    p.add_argument('--prosody-window', type=int, choices=range(30,61), default=60)
    p.add_argument('--prosody-vad', type=int, choices=range(4), default=2)

def make_prosody(args):
    if not 0 <= args.prosody_weight <= 1:
        raise ValueError('prosody weight must be in [0,1]')
    return ProsodyStream(args.prosody_window, args.prosody_vad) if args.prosody else None
