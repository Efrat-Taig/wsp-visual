"""Motion library for the dataset (pure Python, no Blender): each motion turns a time window (t0, t1) in 0..1 of the
clip into the action dicts understood by animate.apply_actions, plus a caption phrase."""

MOTIONS = ["turn_left", "turn_right", "nod", "mouth_open", "play_bow", "head_tilt", "crouch", "hop", "body_turn_left", "body_turn_right"]

PHRASE = {"turn_left": "turns head left", "turn_right": "turns head right", "nod": "nods", "mouth_open": "opens mouth",
          "play_bow": "does a play bow", "head_tilt": "tilts head side to side", "crouch": "crouches", "hop": "hops",
          "body_turn_left": "turns body left", "body_turn_right": "turns body right"}
FRAMING_PHRASE = {"closeup": "close-up", "medium": "medium shot"}


def actions(motion, t0, t1):
    w = t1 - t0
    at = lambda f: round(t0 + f * w, 3)
    if motion in ("turn_left", "turn_right"):
        return [{"fn": "head_turn", "angle": 45 if motion == "turn_left" else -45, "t": [t0, at(0.7)]}]
    if motion == "nod":
        return [{"fn": "nod", "t": [t0, at(0.5), t1], "angle": 45}]
    if motion == "mouth_open":
        return [{"fn": "mouth_open", "t": [t0, at(0.5), t1], "size": 1.0}]
    if motion == "play_bow":
        return [{"fn": "play_bow", "keys": [[t0, 0], [at(0.35), 1], [at(0.7), 1], [t1, 0]], "angle": 28}]
    if motion == "head_tilt":
        return [{"fn": "head_tilt", "keys": [[t0, 0], [at(0.35), 1], [at(0.7), -1], [t1, 0]], "angle": 20}]
    if motion == "crouch":
        return [{"fn": "crouch", "keys": [[t0, 0], [at(0.35), 1], [at(0.7), 1], [t1, 0]], "depth": 0.10}]
    if motion == "hop":
        return [{"fn": "hop", "keys": [[t0, 0], [at(0.25), 1], [at(0.5), 0], [at(0.75), 1], [t1, 0]], "height": 0.15}]
    if motion in ("body_turn_left", "body_turn_right"):
        return [{"fn": "body_turn", "keys": [[t0, 0], [t1, 1]], "angle": 90 if motion.endswith("left") else -90}]
    raise ValueError(motion)


def clip_actions(motion_list):
    """One motion fills 0.10..0.90 of the clip; two motions run one after the other (0.05..0.50, 0.50..0.95)."""
    if len(motion_list) == 1:
        return actions(motion_list[0], 0.10, 0.90)
    return actions(motion_list[0], 0.05, 0.50) + actions(motion_list[1], 0.52, 0.97)


def caption(trigger, motion_list, framing):
    return f"{trigger}, {' then '.join(PHRASE[m] for m in motion_list)}, {FRAMING_PHRASE[framing]}"
