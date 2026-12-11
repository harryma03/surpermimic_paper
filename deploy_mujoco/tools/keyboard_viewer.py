"""Small MuJoCo/GLFW viewer with exclusive robot-control key bindings.

The native passive viewer calls Python key_callback in addition to its built-in
shortcuts. Owning the GLFW callbacks avoids double dispatch without patching
MuJoCo or resetting camera/render state after every key press.
"""
import time

import glfw
import numpy as np
import mujoco


class KeyboardViewer:
    def __init__(self, model, data, keyboard):
        self.model, self.data, self.keyboard = model, data, keyboard
        self.cam = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()
        self.pert = mujoco.MjvPerturb()
        self.window = self.scene = self.context = None
        self._last_frame = 0.
        self._cursor = None
        self._buttons = set()

    def __enter__(self):
        if not glfw.init():
            raise RuntimeError('Cannot initialize GLFW; use a desktop session or --headless')
        try:
            self.window = glfw.create_window(1280, 800, 'D5W — keyboard velocity control', None, None)
            if not self.window:
                raise RuntimeError('Cannot create MuJoCo window; use --headless without a display')
            glfw.make_context_current(self.window)
            glfw.swap_interval(0)
            self.scene = mujoco.MjvScene(self.model, maxgeom=10000)
            self.context = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_150)
            glfw.set_key_callback(self.window, self._key)
            glfw.set_cursor_pos_callback(self.window, self._mouse_move)
            glfw.set_mouse_button_callback(self.window, self._mouse_button)
            glfw.set_scroll_callback(self.window, self._scroll)
            glfw.set_window_focus_callback(self.window, self._focus)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_):
        if self.window:
            glfw.make_context_current(self.window)
        if self.context is not None:
            self.context.free()
            self.context = None
        if self.scene is not None:
            self.scene = None
        if self.window:
            glfw.destroy_window(self.window)
            self.window = None
        glfw.terminate()

    def _key(self, window, key, scancode, action, mods):
        if action not in (glfw.PRESS, glfw.REPEAT):
            return
        if mods & (glfw.MOD_CONTROL | glfw.MOD_ALT | glfw.MOD_SUPER):
            return
        if key == glfw.KEY_F:
            if action == glfw.PRESS:
                self.cam.type = (mujoco.mjtCamera.mjCAMERA_FREE
                                 if self.cam.type == mujoco.mjtCamera.mjCAMERA_TRACKING
                                 else mujoco.mjtCamera.mjCAMERA_TRACKING)
            return
        # Deliberately do not forward to MuJoCo's native viewer shortcuts.
        self.keyboard.key_callback(key)
        if not self.keyboard.running:
            glfw.set_window_should_close(window, True)

    def _mouse_button(self, window, button, action, mods):
        self._cursor = glfw.get_cursor_pos(window)
        if action == glfw.PRESS:
            self._buttons.add(button)
        elif action == glfw.RELEASE:
            self._buttons.discard(button)

    def _focus(self, window, focused):
        if not focused:
            self._buttons.clear()
            self._cursor = None

    def _mouse_move(self, window, x, y):
        if self._cursor is None:
            self._cursor = (x, y)
            return
        dx, dy = x-self._cursor[0], y-self._cursor[1]
        self._cursor = (x, y)
        height = max(glfw.get_window_size(window)[1], 1)
        shift = (glfw.get_key(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS or
                 glfw.get_key(window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS)
        mouse = mujoco.mjtMouse
        if glfw.MOUSE_BUTTON_RIGHT in self._buttons:
            # Tracking recomputes lookat every render; free mode preserves user pan.
            self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            move = mouse.mjMOUSE_MOVE_H if shift else mouse.mjMOUSE_MOVE_V
        elif glfw.MOUSE_BUTTON_LEFT in self._buttons:
            # Standard drag should rotate BOTH axes without requiring Shift.
            self.cam.azimuth -= 180.*dx/height
            if not shift:
                self.cam.elevation = float(np.clip(self.cam.elevation-180.*dy/height, -89., 89.))
            return
        elif glfw.MOUSE_BUTTON_MIDDLE in self._buttons:
            move = mouse.mjMOUSE_ZOOM
        else:
            return
        mujoco.mjv_moveCamera(self.model, move, dx/height, dy/height, self.cam)

    def _scroll(self, window, xoffset, yoffset):
        mujoco.mjv_moveCamera(self.model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0., -.05*yoffset,
                             self.cam)

    def is_running(self):
        return self.window is not None and not glfw.window_should_close(self.window)

    def sync(self):
        glfw.poll_events()
        if not self.is_running():
            return
        now = time.monotonic()
        if now-self._last_frame < 1./60:
            return
        width, height = glfw.get_framebuffer_size(self.window)
        if width <= 0 or height <= 0:
            return
        glfw.make_context_current(self.window)
        viewport = mujoco.MjrRect(0, 0, width, height)
        mujoco.mjv_updateScene(self.model, self.data, self.opt, self.pert, self.cam,
                              mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        mujoco.mjr_render(viewport, self.scene, self.context)
        vx, vy, wz = self.keyboard.read()
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL,
            mujoco.mjtGridPos.mjGRID_TOPLEFT, viewport,
            'W/S: vx   A/D: vy   Q/E: yaw\nSpace: stop   R: reset   Esc: quit\nMouse: rotate / pan / zoom   F: follow/free',
            f'vx={vx:+.2f} m/s\nvy={vy:+.2f} m/s\nwz={wz:+.2f} rad/s', self.context)
        glfw.swap_buffers(self.window)
        self._last_frame = now
