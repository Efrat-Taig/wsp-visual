"""Keyframe animation of rigid parts (no armature). Runs inside Blender.
Angles in degrees. head_turn: positive = toward the character's LEFT (+X). nod: positive = chin down."""
import math

import bpy
from mathutils import Matrix, Vector

import build_character as bc

_last = {}
_impulses = []


def _key(obj, prop, idx, frame, value):
    if idx is None:
        setattr(obj, prop, value)
        obj.keyframe_insert(prop, frame=frame)
    else:
        getattr(obj, prop)[idx] = value
        obj.keyframe_insert(prop, index=idx, frame=frame)
    _last[(obj.name, prop, idx)] = value


def _hold(obj, prop, idx, frame):
    _key(obj, prop, idx, frame, _last.get((obj.name, prop, idx), 0.0))


def _constant_interp(on):
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "CONSTANT" if on else "BEZIER"


def head_turn(parts, angle, start, end):
    h = parts["head"]
    _hold(h, "rotation_euler", 2, start)
    _key(h, "rotation_euler", 2, end, math.radians(angle))
    _impulses.append(("y", start, 10.0 * math.copysign(1, angle)))


def nod(parts, start, mid, end, angle=22):
    h = parts["head"]
    for f, a in ((start, 0.0), (mid, angle), (end, 0.0)):
        _key(h, "rotation_euler", 0, f, math.radians(a))
    _impulses.append(("x", start, 8.0))


def mouth_open(parts, start, peak, end, size=1.0):
    """Small dark rounded shape on the snout scales up and back down (hidden otherwise)."""
    m = parts["mouth_open"]
    for f, v in ((start, 0.0), (peak, size), (end, 0.0)):
        for i in range(3):
            _key(m, "scale", i, f, v)
    _constant_interp(True)
    _key(m, "hide_render", None, start, False)
    _key(m, "hide_render", None, end, True)
    _constant_interp(False)


BODY_PIVOT = Vector((0.0, 0.40, 0.30))     # play bow pivots here: the hind legs' hip


def _root():
    return bpy.data.objects["root"]


def _body_pose(parts, frame, pitch_deg, dz):
    """Rigidly rotate the body about the hind-leg pivot (pitch, +ve = front down) and lower it by dz."""
    th = math.radians(pitch_deg)
    loc = BODY_PIVOT + Matrix.Rotation(th, 3, "X") @ (bc.BODY_C - BODY_PIVOT) + Vector((0, 0, dz))
    for i in range(3):
        _key(parts["body"], "location", i, frame, loc[i])
    _key(parts["body"], "rotation_euler", 0, frame, th)


def play_bow(parts, keys, angle=28.0):
    """Front lowers, rear stays up. keys = [(frame, w 0..1)]. Front legs shorten (feet stay planted), head counter-pitches."""
    for f, w in keys:
        th = math.radians(angle * w)
        _body_pose(parts, f, angle * w, 0.0)
        drop = 0.40 * math.sin(th) - 0.18 * (1 - math.cos(th))      # how far the body underside above the front legs drops
        for leg in ("leg_FL", "leg_FR"):
            _key(parts[leg], "scale", 2, f, 1.0 - drop / 0.30)
        _key(parts["head"], "rotation_euler", 0, f, -0.6 * th)
    _impulses.append(("x", keys[1][0] if len(keys) > 1 else keys[0][0], 8.0))


def crouch(parts, keys, depth=0.10):
    """Whole body lowers, all legs shorten. keys = [(frame, w 0..1)]."""
    for f, w in keys:
        _body_pose(parts, f, 0.0, -depth * w)
        for leg in ("leg_FL", "leg_FR", "leg_BL", "leg_BR"):
            _key(parts[leg], "scale", 2, f, 1.0 - depth * w / 0.30)
    _impulses.append(("x", keys[1][0] if len(keys) > 1 else keys[0][0], 6.0))


def head_tilt(parts, keys, angle=20.0):
    """Sideways head tilt (roll). keys = [(frame, w -1..1)]; +ve = toward the character's left."""
    for f, w in keys:
        _key(parts["head"], "rotation_euler", 1, f, math.radians(angle * w))
    _impulses.append(("y", keys[1][0] if len(keys) > 1 else keys[0][0], 5.0))


def hop(parts, keys, height=0.15):
    """Small hop of the whole puppy. keys = [(frame, w 0..1)]."""
    for f, w in keys:
        _key(_root(), "location", 2, f, height * w)
    for (f0, w0), (f1, w1) in zip(keys, keys[1:]):
        if w1 != w0:
            _impulses.append(("x", f1, 7.0))


def body_turn(parts, keys, angle=90.0):
    """Whole-body turn about the vertical axis through the body. keys = [(frame, w)]; +ve = toward the character's left."""
    for f, w in keys:
        _key(_root(), "rotation_euler", 2, f, math.radians(angle * w))
    _impulses.append(("y", keys[1][0] if len(keys) > 1 else keys[0][0], 10.0))


def _tag_motion(parts, n, swing):
    """Tag keys, every frame: stays hanging vertically while the body pitches (play bow) + optional damped pendulum swing."""
    sc = bpy.context.scene
    tag = parts["tag_body"]
    pitch = []
    for f in range(1, n + 1):
        sc.frame_set(f)
        pitch.append(parts["body"].rotation_euler[0])
    if not swing and max(abs(p) for p in pitch) < 1e-4:
        return
    period = max(4.0, 0.12 * n)
    tau = max(3.0, 0.15 * n)
    for f in range(1, n + 1):
        ang = {"x": 0.0, "y": 0.0}
        if swing:
            for axis, f0, amp in _impulses:
                if f >= f0:
                    t = f - f0
                    ang[axis] += amp * math.exp(-t / tau) * math.sin(2 * math.pi * t / period)
        _key(tag, "rotation_euler", 0, f, -pitch[f - 1] + math.radians(ang["x"]))
        _key(tag, "rotation_euler", 1, f, math.radians(ang["y"]))


def apply_actions(parts, actions, n_frames, tag_swing=False):
    """actions: list of dicts with 'fn' and fractional times 't' (0..1 of the clip), converted to frames."""
    _last.clear()
    _impulses.clear()
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "BEZIER"
    F = lambda t: 1 + round(t * (n_frames - 1))
    for p, i in (("rotation_euler", 0), ("rotation_euler", 2)):
        _key(parts["head"], p, i, 1, 0.0)
    for i in range(3):
        _key(parts["mouth_open"], "scale", i, 1, 0.0)
    _constant_interp(True)
    _key(parts["mouth_open"], "hide_render", None, 1, True)
    _constant_interp(False)
    for a in actions:
        fn, t = a["fn"], a.get("t")
        if fn == "head_turn":
            head_turn(parts, a["angle"], F(t[0]), F(t[1]))
        elif fn == "nod":
            nod(parts, F(t[0]), F(t[1]), F(t[2]), a.get("angle", 22))
        elif fn in ("play_bow", "crouch", "head_tilt", "hop", "body_turn"):
            keys = [(F(t_), w) for t_, w in a["keys"]]
            kw = {k: v for k, v in a.items() if k not in ("fn", "keys")}
            globals()[fn](parts, keys, **kw)
        elif fn == "mouth_open":
            mouth_open(parts, F(t[0]), F(t[1]), F(t[2]), a.get("size", 1.0))
        else:
            raise ValueError(fn)
    _tag_motion(parts, n_frames, tag_swing)


def pose_at(parts):
    """Current pose (after scene.frame_set) for meta/check use."""
    h = parts["head"]
    return {"root_yaw": round(math.degrees(_root().rotation_euler[2]), 2),
            "body_pitch": round(math.degrees(parts["body"].rotation_euler[0]), 2),
            "head_roll": round(math.degrees(h.rotation_euler[1]), 2),
            "hop": round(_root().location[2], 3),
            "head_yaw": round(math.degrees(h.rotation_euler[2]), 2),
            "head_pitch": round(math.degrees(h.rotation_euler[0]), 2),
            "mouth": round(parts["mouth_open"].scale[0], 3)}


CLIPS = {
    "a": {"name": "closeup_turn_left", "camera": "closeup",
          "actions": [{"fn": "head_turn", "angle": 45, "t": [0.10, 0.50]}]},
    "b": {"name": "closeup_mouth_nod", "camera": "closeup",
          "actions": [{"fn": "mouth_open", "t": [0.05, 0.25, 0.45], "size": 1.0},
                      {"fn": "nod", "t": [0.55, 0.75, 0.95], "angle": 45}]},
    "c": {"name": "medium_turn_right", "camera": "medium",
          "actions": [{"fn": "head_turn", "angle": -45, "t": [0.10, 0.60]}]},
}


_HOLD = [[0.0, 0], [0.15, 0]]          # idle lead-in
CLIPS.update({
    "d": {"name": "medium_play_bow", "camera": "medium", "az": 55,
          "actions": [{"fn": "play_bow", "keys": _HOLD + [[0.4, 1], [0.65, 1], [0.9, 0]], "angle": 28},
                      {"fn": "mouth_open", "t": [0.45, 0.55, 0.65], "size": 1.0}]},
    "e": {"name": "closeup_head_tilt", "camera": "closeup",
          "actions": [{"fn": "head_tilt", "keys": _HOLD + [[0.4, 1], [0.65, -1], [0.9, 0]], "angle": 20}]},
    "f": {"name": "medium_crouch", "camera": "medium", "az": 40,
          "actions": [{"fn": "crouch", "keys": _HOLD + [[0.4, 1], [0.65, 1], [0.9, 0]], "depth": 0.10}]},
    "g": {"name": "medium_hop", "camera": "medium",
          "actions": [{"fn": "hop", "keys": _HOLD + [[0.3, 1], [0.45, 0], [0.6, 1], [0.75, 0]], "height": 0.15}]},
    "h": {"name": "medium_body_turn", "camera": "medium",
          "actions": [{"fn": "body_turn", "keys": _HOLD + [[0.75, 1]], "angle": 90}]},
})
