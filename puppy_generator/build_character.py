"""Procedural cartoon puppy from primitives. Runs inside Blender (bpy). Conventions:
character faces -Y; character's LEFT is +X (appears on the right of a front-facing image).
Part names double as mask legend names."""
import colorsys
import math
import os

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector

import deps_path  # noqa: F401
import symbols

HEAD_C = Vector((0.0, -0.28, 0.84))
HEAD_R = Vector((0.42, 0.39, 0.37))          # head ~1.3x the body width
BODY_C = Vector((0.0, 0.20, 0.40))
BODY_RAD, BODY_HALF = 0.32, 0.10             # smaller, rounder body
FRONT_CAP = BODY_C + Vector((0, -BODY_HALF, 0))
SNOUT_C = HEAD_C + Vector((0, -0.31, -0.15))
SNOUT_R = Vector((0.15, 0.12, 0.095))
EYE_R, EYE_INSET = 0.115, 0.012
TAG_R = 0.08
DECAL_Z = 0.0015                             # decals sit 1.5 mm off the surface (glancing views stay inside the silhouette)
EYE_H = EYE_INSET + DECAL_Z                  # flat lens: eyes protrude only 1.5 mm like every other face decal

# collar: ring on the body's front cap, tilted toward the head
_n = (HEAD_C - FRONT_CAP).normalized()
TILT_X = math.atan2(-_n.y, _n.z)
_t = 0.25
COLLAR_R = math.sqrt(BODY_RAD ** 2 - _t ** 2) + 0.012
COLLAR_C = FRONT_CAP + _n * _t


# ---------- colors / materials ----------
def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_linear(h):
    return tuple(srgb_to_linear(c) for c in hex_rgb(h)) + (1.0,)


def lighten(h, f):
    return "#%02X%02X%02X" % tuple(int(round((c + (1 - c) * f) * 255)) for c in hex_rgb(h))


def _fresh_material(name):
    mat = bpy.data.materials.new(name)
    if bpy.app.version < (5, 0):
        mat.use_nodes = True
    mat.node_tree.nodes.clear()
    return mat


def flat_material(name, hex_color):
    mat = _fresh_material(name)
    n = mat.node_tree.nodes
    bsdf = n.new("ShaderNodeBsdfDiffuse")
    bsdf.inputs["Color"].default_value = hex_linear(hex_color)
    out = n.new("ShaderNodeOutputMaterial")
    mat.node_tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def image_material(name, path):
    mat = _fresh_material(name)
    n, l = mat.node_tree.nodes, mat.node_tree.links
    tex = n.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(path)
    tex.interpolation = "Linear"
    bsdf = n.new("ShaderNodeBsdfDiffuse")
    out = n.new("ShaderNodeOutputMaterial")
    l.new(tex.outputs["Color"], bsdf.inputs["Color"])
    l.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def emission_material(name, hex_color):
    mat = _fresh_material(name)
    n = mat.node_tree.nodes
    em = n.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = hex_linear(hex_color)
    em.inputs["Strength"].default_value = 1.0
    out = n.new("ShaderNodeOutputMaterial")
    mat.node_tree.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def mask_palette(part_names):
    """Deterministic unique flat color per part. Background is #000000."""
    pal = {}
    for i, name in enumerate(sorted(part_names)):
        r, g, b = colorsys.hsv_to_rgb((i * 0.381966) % 1.0, 0.9, 1.0 if i % 2 == 0 else 0.6)
        pal[name] = "#%02X%02X%02X" % (round(r * 255), round(g * 255), round(b * 255))
    assert len(set(pal.values())) == len(pal), "mask colors collide"
    return pal


# ---------- mesh builders (bmesh, local space) ----------
def ellipsoid(radii, seg=32, rings=16):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=rings, radius=1.0)
    bm.transform(Matrix.Diagonal((radii[0], radii[1], radii[2], 1.0)))
    return bm


def capsule_y(radius, half_len):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=17, radius=radius)  # 16 rings: none on the equator
    for v in bm.verts:
        v.co.z += half_len if v.co.z > 0 else -half_len
    bm.transform(Matrix.Rotation(math.radians(90), 4, "X"))
    return bm


def cone(r1, r2, depth, seg=32):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r1, radius2=r2, depth=depth)
    return bm


def dome_front(radius):
    """Front (-Y) half of a sphere."""
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=radius)
    geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
    bmesh.ops.bisect_plane(bm, geom=geom, plane_co=(0, 0, 0), plane_no=(0, 1, 0), clear_outer=True)
    return bm


def torus(R, r, segs=56, tsegs=16):
    bm = bmesh.new()
    vs = [[bm.verts.new(((R + r * math.cos(2 * math.pi * j / tsegs)) * math.cos(2 * math.pi * i / segs),
                         (R + r * math.cos(2 * math.pi * j / tsegs)) * math.sin(2 * math.pi * i / segs),
                         r * math.sin(2 * math.pi * j / tsegs)))
           for j in range(tsegs)] for i in range(segs)]
    for i in range(segs):
        for j in range(tsegs):
            bm.faces.new((vs[i][j], vs[(i + 1) % segs][j], vs[(i + 1) % segs][(j + 1) % tsegs], vs[i][(j + 1) % tsegs]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def place(bm, center, rot_deg=(0, 0, 0), matrix=None):
    rot = matrix if matrix is not None else Euler([math.radians(a) for a in rot_deg]).to_matrix().to_4x4()
    bm.transform(Matrix.Translation(center) @ rot)
    return bm


class Surf:
    """Ellipsoid surface. point() walks (a, b) tangent units from direction `base` and returns the surface point
    pushed `off` along the surface normal; used to project/conform parts onto the surface."""

    def __init__(self, center, radii):
        self.c, self.r = Vector(center), Vector(radii)
        self.s = sum(radii) / 3.0

    def point(self, base, a=0.0, b=0.0, off=0.0):
        base = Vector(base).normalized()
        right = Vector((0, 0, 1)).cross(base).normalized()
        up = base.cross(right)
        d = (base + right * (a / self.s) + up * (b / self.s)).normalized()
        t = 1.0 / math.sqrt((d.x / self.r.x) ** 2 + (d.y / self.r.y) ** 2 + (d.z / self.r.z) ** 2)
        n = Vector((d.x / self.r.x ** 2, d.y / self.r.y ** 2, d.z / self.r.z ** 2)).normalized()
        return self.c + d * t + n * off


HEAD = Surf(HEAD_C, HEAD_R)
SNOUT = Surf(SNOUT_C, SNOUT_R)


def conform(bm, surf, base, inset=0.0):
    """Map a mesh built in tangent space (x right, y up, z out of the surface) onto the surface along its normals."""
    for v in bm.verts:
        v.co = surf.point(base, v.co.x, v.co.y, v.co.z - inset)
    return bm


def dir_from(az_deg, el_deg):
    az, el = math.radians(az_deg), math.radians(el_deg)
    return Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))


def grid_local(half, n, z):
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new()
    vs = [[bm.verts.new(((i / n * 2 - 1) * half, (j / n * 2 - 1) * half, z)) for j in range(n + 1)] for i in range(n + 1)]
    for i in range(n):
        for j in range(n):
            f = bm.faces.new((vs[i][j], vs[i + 1][j], vs[i + 1][j + 1], vs[i][j + 1]))
            for lp in f.loops:
                lp[uvl].uv = ((lp.vert.co.x / half + 1) / 2, (lp.vert.co.y / half + 1) / 2)
    return bm


def disc_local(rx, ry, zfunc, cx=0.0, cy=0.0, segs=40, rings=4):
    bm = bmesh.new()
    center = bm.verts.new((cx, cy, zfunc(cx, cy)))
    prev = None
    for k in range(1, rings + 1):
        ring = []
        for s_ in range(segs):
            x = cx + rx * k / rings * math.cos(2 * math.pi * s_ / segs)
            y = cy + ry * k / rings * math.sin(2 * math.pi * s_ / segs)
            ring.append(bm.verts.new((x, y, zfunc(x, y))))
        for s_ in range(segs):
            t = (s_ + 1) % segs
            if prev is None:
                bm.faces.new((center, ring[s_], ring[t]))
            else:
                bm.faces.new((prev[s_], ring[s_], ring[t], prev[t]))
        prev = ring
    return bm


def strip_local(pts, width, z):
    """Ribbon of `width` along a 2D polyline (tangent space)."""
    bm = bmesh.new()
    L, R = [], []
    for i, (x, y) in enumerate(pts):
        x0, y0 = pts[max(i - 1, 0)]
        x1, y1 = pts[min(i + 1, len(pts) - 1)]
        tx, ty = x1 - x0, y1 - y0
        m = math.hypot(tx, ty)
        nx, ny = -ty / m, tx / m
        L.append(bm.verts.new((x + nx * width / 2, y + ny * width / 2, z)))
        R.append(bm.verts.new((x - nx * width / 2, y - ny * width / 2, z)))
    for i in range(len(pts) - 1):
        bm.faces.new((L[i], R[i], R[i + 1], L[i + 1]))
    return bm


def front_disc_uv(radius, segs=48):
    """Flat disc in the XZ plane facing -Y, UV-mapped for a symbol texture."""
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new()
    c = bm.verts.new((0, 0, 0))
    ring = [bm.verts.new((radius * math.cos(2 * math.pi * s / segs), 0, radius * math.sin(2 * math.pi * s / segs)))
            for s in range(segs)]
    for s in range(segs):
        f = bm.faces.new((c, ring[(s + 1) % segs], ring[s]))  # normal -Y
        for lp in f.loops:
            lp[uvl].uv = (lp.vert.co.x / (2 * radius) + 0.5, lp.vert.co.z / (2 * radius) + 0.5)
    return bm


# ---------- the puppy ----------
def build(params, tex_dir):
    """Create the puppy in the current scene. Returns {part name: object}."""
    os.makedirs(tex_dir, exist_ok=True)
    scene = bpy.context.scene
    fur = params["fur"]
    pale = lighten(fur, 0.45)
    sym_fg = params.get("symbol_fg", "#FFFFFF")
    sym_bg = params.get("symbol_bg", "#243447")
    parts = {}
    # invisible root (not a part, no mask): whole-body turn / hop. Pivot on the ground under the body.
    root = bpy.data.objects.new("root", None)
    root.location = (0.0, BODY_C.y, 0.0)
    scene.collection.objects.link(root)

    def H(x, y, z):
        return HEAD_C + Vector((x, y, z))

    def add(name, bm, origin, color=None, mat=None, hide=False):
        origin = Vector(origin)
        bm.transform(Matrix.Translation(-origin))
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        for p in me.polygons:
            p.use_smooth = True
        ob = bpy.data.objects.new(name, me)
        ob.location = origin
        scene.collection.objects.link(ob)
        me.materials.append(mat or flat_material(name, color))
        ob.hide_render = hide
        parts[name] = ob
        return ob

    # body, head, legs
    add("body", place(capsule_y(BODY_RAD, BODY_HALF), BODY_C), BODY_C, fur)
    add("head", place(ellipsoid(HEAD_R), HEAD_C), HEAD_C, fur)
    for nm, x, y in (("leg_FL", 0.16, 0.0), ("leg_FR", -0.16, 0.0), ("leg_BL", 0.16, 0.40), ("leg_BR", -0.16, 0.40)):
        c = Vector((x, y, 0.15))
        add(nm, place(cone(0.075, 0.075, 0.3, 24), c), Vector((x, y, 0.0)), fur)   # origin at the foot: scaling shortens the leg

    # ears
    shape = params.get("ear_shape", "pointed")
    for side, sx in (("L", 1), ("R", -1)):
        if shape == "pointed":
            c = H(0.27 * sx, 0.02, 0.36)
            bm = place(cone(0.12, 0.0, 0.34), c, (0, 15 * sx, 0))
        elif shape == "floppy":
            c = H(0.40 * sx, 0.03, -0.02)
            bm = place(ellipsoid((0.07, 0.11, 0.2)), c, (0, -10 * sx, 0))
        else:  # round
            c = H(0.27 * sx, 0.02, 0.32)
            bm = place(ellipsoid((0.13, 0.05, 0.13)), c, (0, 20 * sx, 0))
        add("ear_" + side, bm, c, fur)

    # small flat snout, small round nose
    add("snout", place(ellipsoid(SNOUT_R), SNOUT_C), SNOUT_C, pale)
    nc = SNOUT.point(dir_from(0, 22), 0, 0, -0.012)
    add("nose", place(ellipsoid((0.048, 0.036, 0.034)), nc), nc, "#2A2A2A")

    # cartoon mouth: dark "w" line decal on the lower snout + a small dark rounded shape that scales up for "open"
    mb = dir_from(0, -32)
    w = 0.075
    pts = [(x, -0.022 * math.sin(math.pi * abs(x) / w) - 0.004) for x in
           [(-w + i * 2 * w / 40) for i in range(41)]]
    add("mouth_line", conform(strip_local(pts, 0.007, DECAL_Z), SNOUT, mb), SNOUT.point(mb), "#3A1A1A")
    add("mouth_open", conform(disc_local(0.05, 0.036, lambda x, y: 2 * DECAL_Z, 0, -0.026), SNOUT, mb), SNOUT.point(mb, 0, -0.026),
        "#2B0F14", hide=True)

    # eyes: large, low, close together; every piece is built in tangent space and conformed onto the head surface
    zf = lambda x, y: EYE_H * math.sqrt(max(0.0, 1 - (x * x + y * y) / EYE_R ** 2))
    for side, sx in (("L", 1), ("R", -1)):
        base = dir_from(20 * sx, -2)
        o = HEAD.point(base)
        add("eye_" + side, conform(ellipsoid((EYE_R, EYE_R, EYE_H)), HEAD, base, EYE_INSET), o, "#FFFFFF")
        add("iris_" + side, conform(disc_local(0.062, 0.062, lambda x, y: zf(x, y) + DECAL_Z), HEAD, base, EYE_INSET),
            o, params["iris"])
        add("highlight_" + side, conform(disc_local(0.02, 0.02, lambda x, y: zf(x, y) + 2 * DECAL_Z, 0.032, 0.034, 24, 2),
                                         HEAD, base, EYE_INSET), o, "#FFFFFF")


    # brand details
    badge_png = os.path.join(tex_dir, params["name"] + "_badge.png")
    symbols.make_symbol(params["badge"], badge_png, sym_fg, sym_bg, params.get("badge_letter"))
    bb = dir_from(0, 55)
    add("badge", conform(grid_local(params["badge_size"], 14, DECAL_Z), HEAD, bb), HEAD_C,
        mat=image_material(params["name"] + "_badge", badge_png))
    sx = 1 if params["cheek_spot"] == "left" else -1
    cb = dir_from(48 * sx, -18)
    add("cheek_spot", conform(disc_local(0.07, 0.07, lambda x, y: DECAL_Z), HEAD, cb), HEAD_C, params["spot_color"])

    # collar (torus around the neck) + hanging tag, all parented to the BODY
    add("collar", place(torus(COLLAR_R, 0.045), COLLAR_C, (math.degrees(TILT_X), 0, 0)), COLLAR_C,
        params.get("collar", "#C0392B"))
    front = COLLAR_C + COLLAR_R * Vector((0, -math.cos(TILT_X), -math.sin(TILT_X)))   # lowest front point of the collar
    rc = front + Vector((0, -0.005, -0.04))   # ring hangs just below the collar tube
    add("tag_ring", place(torus(0.028, 0.009, 32, 12), rc, (90, 0, 0)), rc, params.get("tag_color", "#D9B44A"))
    pivot = rc + Vector((0, 0, -0.028 + 0.012))          # top of the tag, where it hangs from the ring
    tc = pivot + Vector((0, 0, -TAG_R + 0.012))
    add("tag_body", place(cone(TAG_R, TAG_R, 0.02, 40), tc, (90, 0, 0)), pivot, params.get("tag_color", "#D9B44A"))
    tag_png = os.path.join(tex_dir, params["name"] + "_tag.png")
    symbols.make_symbol(params.get("tag_symbol", 2), tag_png, sym_fg, sym_bg, params.get("tag_letter"))
    fc = tc + Vector((0, -0.0105, 0))
    add("tag_face", place(front_disc_uv(TAG_R * 0.88), fc), fc, mat=image_material(params["name"] + "_tag", tag_png))

    # hierarchy: body -> head -> (ears, snout -> mouth, nose, eyes -> irises/highlights, badge, spot); body -> collar, ring, tag
    hier = {"body": "root", "leg_FL": "root", "leg_FR": "root", "leg_BL": "root", "leg_BR": "root", "head": "body",
            "collar": "body", "tag_ring": "body", "tag_body": "body", "tag_face": "tag_body",
            "ear_L": "head", "ear_R": "head", "snout": "head", "nose": "head",
            "mouth_line": "snout", "mouth_open": "snout", "eye_L": "head", "eye_R": "head", "iris_L": "eye_L",
            "iris_R": "eye_R", "highlight_L": "eye_L", "highlight_R": "eye_R", "badge": "head", "cheek_spot": "head"}
    for child, parent in hier.items():
        ch, pa = parts[child], (root if parent == "root" else parts[parent])
        ch.parent = pa
        ch.matrix_parent_inverse = Matrix.Translation(-pa.location)   # all rest rotations are identity
    return parts
