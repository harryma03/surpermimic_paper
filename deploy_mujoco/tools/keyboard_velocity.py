"""Thread-safe incremental commands for MuJoCo viewer key_callback (no Tk)."""
from threading import Lock

import numpy as np


class KeyboardVelocity:
    HELP = ('Focus MuJoCo window: W/S vx +/-0.2 m/s, A/D vy +/-0.2 m/s, '
            'Q/E yaw +/-0.2 rad/s; Space stop, R reset, Esc quit; F follow/free camera. '
            'Commands persist until changed; these are increments, not held-key controls.')

    def __init__(self, command, ranges):
        self._lock = Lock()
        self._command = np.asarray(command, dtype=np.float32).copy()
        self._bounds = np.asarray([ranges[k] for k in ('vx', 'vy', 'wz')])
        self._reset = False
        self.running = True

    def key_callback(self, key):
        edits = {ord('W'): (0, .2), ord('S'): (0, -.2),
                 ord('A'): (1, .2), ord('D'): (1, -.2),
                 ord('Q'): (2, .2), ord('E'): (2, -.2)}
        with self._lock:
            if key in edits:
                axis, delta = edits[key]
                self._command[axis] = np.clip(self._command[axis] + delta,
                                               *self._bounds[axis])
            elif key == 32:
                self._command[:] = 0
            elif key == ord('R'):
                self._command[:] = 0
                self._reset = True
            elif key == 256:  # GLFW_KEY_ESCAPE
                self.running = False
            else:
                return
            command = self._command.copy()
        print(f'Command vx={command[0]:+.2f}, vy={command[1]:+.2f} m/s, '
              f'wz={command[2]:+.2f} rad/s', flush=True)

    def read(self):
        with self._lock:
            return self._command.copy()

    def consume_reset(self):
        with self._lock:
            reset, self._reset = self._reset, False
            return reset
