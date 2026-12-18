# Blender scene: renders real Ichara landmark recordings as light sculptures.
# Usage: blender -b -P scene.py -- MODE SIGN OUT [extra]
#   MODE=still  : one frame of SIGN at time fraction extra (0..1)
#   MODE=seq    : hero sequence, N frames -> OUT/####.png
#   MODE=portrait: long-exposure portrait of the whole sign
import bpy, bmesh, json, sys, math, os, random
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index('--') + 1:]
MODE, SIGN, OUT = argv[0], argv[1], argv[2]
EXTRA = argv[3] if len(argv) > 3 else None
HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, 'signs.json')))[SIGN]

BONES = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),
         (9,13),(13,14),(14,15),(15,16),(13,17),(0,17),(17,18),(18,19),(19,20)]
TIPS = [4, 8, 12, 16, 20]
SAND = (0.93, 0.87, 0.80)
ORANGE = (1.0, 0.36, 0.09)
EMBER = (1.0, 0.52, 0.22)

# ------------------------------------------------------------------ data
def to_world(p, depth):
    return np.stack([p[..., 0], depth, -p[..., 1]], -1)

def hand_world(h):
    a = np.array(h['xyz'])                       # 30,21,3
    dz = (a[..., 2] - a[:, :1, 2]) * 0.8          # depth relative to wrist
    return to_world(a, dz)

HANDS = [hand_world(h) for h in D['hands']]
SIDES = [h['side'] for h in D['hands']]
POSE = to_world(np.array(D['pose']), np.full((30, 5), 0.35))
FACE = to_world(np.array(D['face']), np.full((30, 8), 0.35))

def catmull(arr, u):
    """arr: (30, ...) ; u in [0, 29]"""
    i = int(math.floor(u)); t = u - i
    p = lambda k: arr[min(max(k, 0), 29)]
    p0, p1, p2, p3 = p(i - 1), p(i), p(i + 1), p(i + 2)
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)

# ------------------------------------------------------------------ scene
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = 'CYCLES'
try:
    pr = bpy.context.preferences.addons['cycles'].preferences
    pr.compute_device_type = 'OPTIX'
    pr.get_devices()
    for dv in pr.devices:
        dv.use = dv.type != 'CPU'
    sc.cycles.device = 'GPU'
    print('DEVICES', [(d.name, d.type, d.use) for d in pr.devices])
except Exception as e:
    print('GPU setup failed', e)
sc.cycles.samples = int(os.environ.get('SAMPLES', 96))
sc.cycles.use_denoising = True
try: sc.cycles.denoiser = 'OPTIX'
except Exception: pass
sc.cycles.max_bounces = 6
sc.render.film_transparent = False
sc.view_settings.view_transform = 'AgX'
for lk in ('AgX - Punchy', 'Punchy'):
    try: sc.view_settings.look = lk; break
    except Exception: pass
sc.view_settings.exposure = float(os.environ.get('EXPO', 0.0))

def mat_emit(name, col, strength, alpha_attr=False, rough_glass=False):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    em = nt.nodes.new('ShaderNodeEmission'); em.inputs[0].default_value = (*col, 1); em.inputs[1].default_value = strength
    if alpha_attr:
        at = nt.nodes.new('ShaderNodeAttribute'); at.attribute_name = 't'
        pw = nt.nodes.new('ShaderNodeMath'); pw.operation = 'POWER'; pw.inputs[1].default_value = 2.2
        nt.links.new(at.outputs['Fac'], pw.inputs[0])
        ml = nt.nodes.new('ShaderNodeMath'); ml.operation = 'MULTIPLY'; ml.inputs[1].default_value = strength
        nt.links.new(pw.outputs[0], ml.inputs[0]); nt.links.new(ml.outputs[0], em.inputs[1])
        tr = nt.nodes.new('ShaderNodeBsdfTransparent')
        mx = nt.nodes.new('ShaderNodeMixShader')
        nt.links.new(pw.outputs[0], mx.inputs[0]); nt.links.new(tr.outputs[0], mx.inputs[1]); nt.links.new(em.outputs[0], mx.inputs[2])
        nt.links.new(mx.outputs[0], out.inputs[0])
    else:
        nt.links.new(em.outputs[0], out.inputs[0])
    return m

M_JOINT = mat_emit('joint', (0.95, 0.80, 0.66), 1.8)
M_TIP = mat_emit('tip', (1.0, 0.22, 0.03), 3.2)
M_BONE = mat_emit('bone', (0.95, 0.80, 0.66), 1.1)
M_TRAIL = mat_emit('trail', (1.0, 0.25, 0.04), 6.5, alpha_attr=True)
M_BODY = mat_emit('body', (0.95, 0.80, 0.66), 0.32)
M_DUST = mat_emit('dust', EMBER, 2.2)
M_GHOST = mat_emit('ghost', (0.95, 0.80, 0.66), 0.7)
def lerp(a, b, t): return tuple(x + (y - x) * t for x, y in zip(a, b))
JM = [mat_emit(f'j{i}', lerp((0.95, 0.80, 0.66), (1.0, 0.22, 0.03), (i / 4) ** 1.3), 1.8 + 1.4 * (i / 4)) for i in range(5)]
M_GHOSTTIP = mat_emit('ghosttip', ORANGE, 5.0)

# world: dusk gradient (ember horizon, near-black zenith)
w = bpy.data.worlds.new('dusk'); sc.world = w; w.use_nodes = True
nt = w.node_tree; nt.nodes.clear()
o = nt.nodes.new('ShaderNodeOutputWorld'); bg = nt.nodes.new('ShaderNodeBackground')
tc = nt.nodes.new('ShaderNodeTexCoord'); sep = nt.nodes.new('ShaderNodeSeparateXYZ')
cr = nt.nodes.new('ShaderNodeValToRGB')
ma = nt.nodes.new('ShaderNodeMath'); ma.operation = 'MULTIPLY_ADD'; ma.inputs[1].default_value = 0.5; ma.inputs[2].default_value = 0.5
nt.links.new(tc.outputs['Generated'], sep.inputs[0]); nt.links.new(sep.outputs['Z'], ma.inputs[0]); nt.links.new(ma.outputs[0], cr.inputs[0])
el = cr.color_ramp.elements
el[0].position = 0.40; el[0].color = (0.004, 0.0028, 0.0022, 1)
el[1].position = 0.60; el[1].color = (0.003, 0.0022, 0.002, 1)
e = el.new(0.5005); e.color = (0.012, 0.005, 0.003, 1)
e = el.new(0.52); e.color = (0.03, 0.009, 0.004, 1)
e = el.new(0.497); e.color = (0.02, 0.006, 0.003, 1)
nt.links.new(cr.outputs[0], bg.inputs[0]); bg.inputs[1].default_value = 1.0
nt.links.new(bg.outputs[0], o.inputs[0])

# sea: dark glossy water with small waves (reflects the glow)
FLOOR_Z = float(os.environ.get('FLOOR', -1.55))
bpy.ops.mesh.primitive_plane_add(size=80, location=(0, 10, FLOOR_Z))
sea = bpy.context.object
m = bpy.data.materials.new('sea'); m.use_nodes = True; nt = m.node_tree
bs = nt.nodes['Principled BSDF']
bs.inputs['Base Color'].default_value = (0.004, 0.003, 0.0025, 1)
bs.inputs['Roughness'].default_value = 0.12
bs.inputs['Specular IOR Level'].default_value = 0.7
nz = nt.nodes.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = 3.0; nz.inputs['Detail'].default_value = 6
mp = nt.nodes.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (1, 7, 1)
tc = nt.nodes.new('ShaderNodeTexCoord'); nt.links.new(tc.outputs['Object'], mp.inputs[0]); nt.links.new(mp.outputs[0], nz.inputs[0])
bp = nt.nodes.new('ShaderNodeBump'); bp.inputs['Strength'].default_value = 0.22
nt.links.new(nz.outputs['Fac'], bp.inputs['Height']); nt.links.new(bp.outputs[0], bs.inputs['Normal'])
sea.data.materials.append(m)

# big soft dusk glow behind the subject
def glow_plane(loc, size, strength):
    bpy.ops.mesh.primitive_plane_add(size=size, location=loc, rotation=(math.radians(90), 0, 0))
    g = bpy.context.object
    m = bpy.data.materials.new('glow'); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    o = nt.nodes.new('ShaderNodeOutputMaterial'); em = nt.nodes.new('ShaderNodeEmission')
    tc = nt.nodes.new('ShaderNodeTexCoord'); gr = nt.nodes.new('ShaderNodeTexGradient'); gr.gradient_type = 'SPHERICAL'
    mp = nt.nodes.new('ShaderNodeMapping'); mp.inputs['Location'].default_value = (-1, -1, 0)
    mp.inputs['Scale'].default_value = (2, 2, 2)
    nt.links.new(tc.outputs['UV'], mp.inputs[0]); nt.links.new(mp.outputs[0], gr.inputs[0])
    pw = nt.nodes.new('ShaderNodeMath'); pw.operation = 'POWER'; pw.inputs[1].default_value = 3.2
    nt.links.new(gr.outputs['Fac'], pw.inputs[0])
    cr = nt.nodes.new('ShaderNodeValToRGB'); nt.links.new(pw.outputs[0], cr.inputs[0])
    cr.color_ramp.elements[0].color = (0, 0, 0, 1); cr.color_ramp.elements[1].color = (1.0, 0.30, 0.06, 1)
    e = cr.color_ramp.elements.new(0.75); e.color = (1.0, 0.45, 0.16, 1)
    nt.links.new(cr.outputs[0], em.inputs[0]); em.inputs[1].default_value = strength
    nt.links.new(em.outputs[0], o.inputs[0]); g.data.materials.append(m)
    return g

# distant warm sun glow below the horizon line (lights the sea)
bpy.ops.object.light_add(type='AREA', location=(0, 40, FLOOR_Z + 0.4))
sun = bpy.context.object; sun.data.size = 30; sun.data.energy = 9000; sun.data.color = (1, .45, .18)
sun.rotation_euler = (math.radians(90), 0, 0)
sun.visible_camera = False
sun.data.energy = 0

# ------------------------------------------------------------------ primitives
bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=1)
SPH = bpy.context.object.data; bpy.data.objects.remove(bpy.context.object)
bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=1, depth=1)
CYL = bpy.context.object.data; bpy.data.objects.remove(bpy.context.object)

def sphere(mat, r):
    me = SPH.copy(); me.materials.append(mat)
    ob = bpy.data.objects.new('s', me); sc.collection.objects.link(ob); ob.scale = (r, r, r); return ob

def cyl(mat, r):
    me = CYL.copy(); me.materials.append(mat)
    ob = bpy.data.objects.new('c', me); sc.collection.objects.link(ob); ob['r'] = r; return ob

def place_cyl(ob, a, b):
    a, b = Vector(a), Vector(b); d = b - a
    ob.location = (a + b) / 2
    ob.rotation_mode = 'QUATERNION'
    ob.rotation_quaternion = d.normalized().to_track_quat('Z', 'Y') if d.length > 1e-6 else (1, 0, 0, 0)
    ob.scale = (ob['r'], ob['r'], max(d.length, 1e-4))

class Skeleton:
    def __init__(self, ghost=False, jr=0.022, br=0.0075, mats=None):
        mj, mt, mb = mats if mats else ((M_GHOST, M_GHOSTTIP, M_GHOST) if ghost else (M_JOINT, M_TIP, M_BONE))
        def jm(k):
            if ghost: return mt if k in TIPS else mj
            return JM[0 if k == 0 else (k - 1) % 4 + 1]
        self.j = [sphere(jm(k), jr * (1.3 if k in TIPS else 1)) for k in range(21)]
        self.b = [cyl(mb, br) for _ in BONES]
    def set(self, P):
        for k, o in enumerate(self.j): o.location = P[k]
        for (a, b), o in zip(BONES, self.b): place_cyl(o, P[a], P[b])

class Body:
    def __init__(self):
        self.face = [sphere(M_BODY, 0.016) for _ in range(8)]
        self.pj = [sphere(M_BODY, 0.02) for _ in range(4)]
        self.links = [cyl(M_BODY, 0.0035) for _ in range(5)]
    def set(self, u, hands_now):
        F = catmull(FACE, u); P = catmull(POSE, u)
        for k, o in enumerate(self.face): o.location = F[k]
        ls, rs, le, re = P[1], P[2], P[3], P[4]
        for o, p in zip(self.pj, (ls, rs, le, re)): o.location = p
        place_cyl(self.links[0], ls, rs); place_cyl(self.links[1], ls, le); place_cyl(self.links[2], rs, re)
        wl = wr = None
        for side, H in hands_now:
            if side == 'L': wl = H[0]
            else: wr = H[0]
        place_cyl(self.links[3], le, wl if wl is not None else le)
        place_cyl(self.links[4], re, wr if wr is not None else re)

def tube(points, radius, name='trail'):
    """points: (n,3) ; builds tapered tube with attribute t (0 old -> 1 new)."""
    n = len(points); ring = 8
    me = bpy.data.meshes.new(name); bm = bmesh.new()
    verts = []
    for i, p in enumerate(points):
        p = Vector(p)
        tng = Vector(points[min(i + 1, n - 1)]) - Vector(points[max(i - 1, 0)])
        if tng.length < 1e-6: tng = Vector((0, 0, 1))
        tng.normalize(); ax = tng.orthogonal().normalized(); ay = tng.cross(ax)
        t = i / (n - 1); r = radius * (0.15 + 0.85 * t)
        verts.append([bm.verts.new(p + (ax * math.cos(a) + ay * math.sin(a)) * r) for a in [2 * math.pi * k / ring for k in range(ring)]])
    for i in range(n - 1):
        for k in range(ring):
            bm.faces.new((verts[i][k], verts[i][(k + 1) % ring], verts[i + 1][(k + 1) % ring], verts[i + 1][k]))
    bm.to_mesh(me); bm.free()
    at = me.attributes.new('t', 'FLOAT', 'POINT')
    at.data.foreach_set('value', [i / (n - 1) for i in range(n) for _ in range(ring)])
    for p in me.polygons: p.use_smooth = True
    me.materials.append(M_TRAIL)
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob); return ob

def dust(center, spread, count, seed=3):
    rnd = random.Random(seed)
    for _ in range(count):
        p = Vector(center) + Vector((rnd.gauss(0, spread[0]), rnd.uniform(-spread[1], spread[1] * 2.5), rnd.gauss(0, spread[2])))
        if p.z < FLOOR_Z + 0.05: continue
        sphere(M_DUST, rnd.uniform(0.003, 0.009)).location = p

# ------------------------------------------------------------------ camera
allp = np.concatenate([H.reshape(-1, 3) for H in HANDS] + [FACE.reshape(-1, 3), POSE[:, 1:].reshape(-1, 3)])
lo, hi = allp.min(0), allp.max(0)
hp = np.concatenate([H.reshape(-1, 3) for H in HANDS] + [FACE.reshape(-1, 3)])
hlo, hhi = hp.min(0), hp.max(0); C = (hlo + hhi) / 2
sea.location.z = float(os.environ.get('SEA', -0.14))
cam_d = bpy.data.cameras.new('cam'); cam = bpy.data.objects.new('cam', cam_d); sc.collection.objects.link(cam); sc.camera = cam
cam_d.lens = 85
cam_d.dof.use_dof = True; cam_d.dof.aperture_fstop = float(os.environ.get('FSTOP', 1.4))

def aim(az_deg, dist, target, height=0.15):
    az = math.radians(az_deg)
    t = Vector(target)
    cam.location = t + Vector((math.sin(az) * dist, -math.cos(az) * dist, height))
    cam.rotation_euler = (t - cam.location).to_track_quat('-Z', 'Y').to_euler()
    cam_d.dof.focus_distance = (t - cam.location).length

def setres(w, h):
    sc.render.resolution_x, sc.render.resolution_y = w, h; sc.render.resolution_percentage = 100

def hands_at(u):
    return [(s, catmull(H, u)) for s, H in zip(SIDES, HANDS)]

def trails_at(u, span, step=0.25):
    obs = []
    u0 = max(0.0, u - span)
    us = np.arange(u0, u + 1e-6, step)
    if len(us) < 3: return obs
    for s, H in zip(SIDES, HANDS):
        for tip in TIPS + [0]:
            pts = np.array([catmull(H, x)[tip] for x in us])
            if np.linalg.norm(pts[-1] - pts[0]) < 0.02 and len(pts) < 6: continue
            obs.append(tube(pts, 0.016 if tip else 0.009))
    return obs

def render(path):
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)

span = (hhi - hlo) * np.array([1, 1, 1.0]) + np.array([0.5, 0, 0.6])
size = max(span[0], span[2])
DIST = float(os.environ.get('DIST', (size * float(os.environ.get('FIT', 1.12)) / 2) / math.tan(math.atan(18 / 85))))
dust(C, (size * .7, size * .9, size * .55), 150)
glow_plane((C[0] + 0.3, C[1] + 14, C[2] - 0.6), 26, float(os.environ.get('GLOW', 0.55)))

if MODE in ('still', 'seq'):
    setres(int(os.environ.get('W', 1200)), int(os.environ.get('H', 1350)))
    skels = [Skeleton() for _ in HANDS]; body = Body()
    N = int(os.environ.get('N', 72))
    frames = [float(EXTRA or 0.6)] if MODE == 'still' else [i / (N - 1) for i in range(N)]
    for fi, fr in enumerate(frames):
        u = fr * 29
        hs = hands_at(u)
        for sk, (s, P) in zip(skels, hs): sk.set(P)
        body.set(u, hs)
        tr = trails_at(u, 9)
        tgt = C + np.array([0, 0, 0.05])
        aim(-14 + 28 * fr, DIST, tgt, height=float(os.environ.get('CAMH', 0.9)))
        render(OUT if MODE == 'still' else os.path.join(OUT, f'{fi:03d}.png'))
        for o in tr:
            me = o.data; bpy.data.objects.remove(o); bpy.data.meshes.remove(me)

elif MODE == 'portrait':
    setres(int(os.environ.get('W', 1200)), int(os.environ.get('H', 1500)))
    ks = list(range(0, 29, 4))
    for n, k in enumerate(ks):
        a = (n + 1) / len(ks)
        mats = (mat_emit('gj', (0.95, 0.80, 0.66), 0.08 + 0.32 * a), mat_emit('gt', (1.0, 0.25, 0.04), 0.3 + 1.2 * a), mat_emit('gb', (0.95, 0.80, 0.66), 0.05 + 0.25 * a))
        for s, P in hands_at(k):
            Skeleton(ghost=True, jr=0.012, br=0.0035, mats=mats).set(P)
    for s, P in hands_at(29):
        Skeleton().set(P)
    Body().set(29, hands_at(29))
    trails_at(29, 29, step=0.2)
    aim(float(EXTRA or -18), DIST, C + np.array([0, 0, 0.05]), height=0.35)
    render(OUT)
print('DONE')
