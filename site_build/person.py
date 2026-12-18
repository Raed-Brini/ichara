# Half-body figure driven by a real Ichara recording.
# blender -b -P person.py -- MODE SIGN OUTDIR [frac]
#   MODE=still : one frame at frac -> OUTDIR/fig.png + OUTDIR/ovl.png
#   MODE=seq   : N frames -> OUTDIR/fig_###.png + OUTDIR/ovl_###.png
import bpy, json, sys, os, math, random
import numpy as np
from mathutils import Vector, Matrix, Quaternion

argv = sys.argv[sys.argv.index('--') + 1:]
MODE, SIGN, OUT = argv[0], argv[1], argv[2]
FRAC = float(argv[3]) if len(argv) > 3 else 0.6
E = lambda k, d: float(os.environ.get(k, d))
HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, 'signs.json')))[SIGN]
os.makedirs(OUT, exist_ok=True)

BONES = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),
         (9,13),(13,14),(14,15),(15,16),(13,17),(0,17),(17,18),(18,19),(19,20)]
TIPS = [4, 8, 12, 16, 20]
BODY_DEPTH = 0.35

# ---------------------------------------------------------------- data (world: X right, Y away from camera, Z up)
def W(p, depth): return np.stack([p[..., 0], depth, -p[..., 1]], -1)
hands = []
for h in D['hands']:
    a = np.array(h['xyz'])
    if sum(h['present']) < 15: continue          # ignore brief, unreliable detections
    dz = (a[..., 2] - a[:, :1, 2]) * 0.8
    hands.append((h['side'], W(a, dz)))
POSE = W(np.array(D['pose']), np.full((30, 5), BODY_DEPTH))
FACE = W(np.array(D['face']), np.full((30, 8), BODY_DEPTH))
# per-frame rescale: the recorder sometimes keeps a stale shoulder scale for a few frames,
# which makes the whole body shrink and grow; normalise every frame by its own shoulder width
_sw = np.linalg.norm(POSE[:, 1, [0, 2]] - POSE[:, 2, [0, 2]], axis=1)
_ref = np.median(_sw[_sw > 0.9]) if (_sw > 0.9).any() else _sw.max()
_c = (POSE[:, 1] + POSE[:, 2]) / 2
def _fix(A, depth=False):
    A = A.copy()
    for t in range(30):
        k = _ref / max(_sw[t], 1e-3)
        A[t, :, 0] = _c[t, 0] + (A[t, :, 0] - _c[t, 0]) * k
        A[t, :, 2] = _c[t, 2] + (A[t, :, 2] - _c[t, 2]) * k
        if depth: A[t, :, 1] = A[t, :, 1] * k
    return A
POSE, FACE = _fix(POSE), _fix(FACE)
hands = [(sd, _fix(H, True)) for sd, H in hands]

def cat(arr, u):
    i = int(math.floor(u)); t = u - i
    p = lambda k: arr[min(max(k, 0), 29)]
    p0, p1, p2, p3 = p(i - 1), p(i), p(i + 1), p(i + 2)
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)

# ---------------------------------------------------------------- scene
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = 'CYCLES'
pr = bpy.context.preferences.addons['cycles'].preferences
pr.compute_device_type = 'OPTIX'; pr.get_devices()
for dv in pr.devices: dv.use = dv.type != 'CPU'
sc.cycles.device = 'GPU'
sc.cycles.use_denoising = True
try: sc.cycles.denoiser = 'OPTIX'
except Exception: pass
sc.view_settings.view_transform = 'AgX'
for lk in ('AgX - Punchy', 'Punchy'):
    try: sc.view_settings.look = lk; break
    except Exception: pass
sc.render.resolution_x = int(E('W', 960)); sc.render.resolution_y = int(E('H', 1080)); sc.render.resolution_percentage = 100

FIG = bpy.data.collections.new('fig'); sc.collection.children.link(FIG)
OVL = bpy.data.collections.new('ovl'); sc.collection.children.link(OVL)
ENV = bpy.data.collections.new('env'); sc.collection.children.link(ENV)

def new_mat(name):
    m = bpy.data.materials.new(name); m.use_nodes = True; return m, m.node_tree.nodes['Principled BSDF']

M_SKIN, b = new_mat('skin')
b.inputs['Base Color'].default_value = (0.36, 0.205, 0.14, 1)
b.inputs['Roughness'].default_value = 0.42
b.inputs['Subsurface Weight'].default_value = 0.35
b.inputs['Subsurface Radius'].default_value = (1.0, 0.45, 0.25)
b.inputs['Subsurface Scale'].default_value = 0.06
b.inputs['Specular IOR Level'].default_value = 0.45
M_SHIRT, b = new_mat('shirt')
b.inputs['Base Color'].default_value = (0.022, 0.018, 0.016, 1)
b.inputs['Roughness'].default_value = 0.88
b.inputs['Sheen Weight'].default_value = 1.0
b.inputs['Sheen Tint'].default_value = (1.0, 0.8, 0.6, 1)
M_HAIR, b = new_mat('hair')
b.inputs['Base Color'].default_value = (0.012, 0.009, 0.008, 1)
b.inputs['Roughness'].default_value = 0.55
b.inputs['Coat Weight'].default_value = 0.2

def emit(name, col, s):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    o = nt.nodes.new('ShaderNodeOutputMaterial'); e = nt.nodes.new('ShaderNodeEmission')
    e.inputs[0].default_value = (*col, 1); e.inputs[1].default_value = s; nt.links.new(e.outputs[0], o.inputs[0]); return m

# ---------------------------------------------------------------- metaball families (separate names = they never merge)
def family(name, mat, res=0.014):
    mb = bpy.data.metaballs.new(name); mb.resolution = res; mb.render_resolution = res; mb.threshold = 0.6
    ob = bpy.data.objects.new(name, mb); FIG.objects.link(ob)
    if mat: mb.materials.append(mat)
    return mb

def q_from_x(d):
    d = Vector(d)
    return d.normalized().to_track_quat('X', 'Z') if d.length > 1e-6 else Quaternion()

def capsule(mb, a, b, r, stiff=2.0):
    a, b = Vector(a), Vector(b); el = mb.elements.new(type='CAPSULE')
    el.co = (a + b) / 2; el.rotation = q_from_x(b - a); el.size_x = max((b - a).length / 2, 1e-3)
    el.radius = r; el.stiffness = stiff; return el

def ball(mb, c, r, stiff=2.0, neg=False):
    el = mb.elements.new(type='BALL'); el.co = Vector(c); el.radius = r; el.stiffness = stiff; el.use_negative = neg; return el

def ellip(mb, c, rot, sx, sy, sz, r=1.0, stiff=2.0, neg=False):
    el = mb.elements.new(type='ELLIPSOID'); el.co = Vector(c); el.rotation = rot
    el.size_x, el.size_y, el.size_z = sx, sy, sz; el.radius = r; el.stiffness = stiff; el.use_negative = neg; return el

FAM = {k: family(k, m) for k, m in (('Shirt', M_SHIRT), ('Head', M_SKIN), ('Hair', M_HAIR), ('HandA', M_SKIN), ('HandB', M_SKIN))}
FAM['HandA'].resolution = FAM['HandA'].render_resolution = 0.009
FAM['HandB'].resolution = FAM['HandB'].render_resolution = 0.009

TH = 0.6
def V(R, s=2.0):
    """metaball radius that gives a visible surface radius R at stiffness s"""
    return R / math.sqrt(1 - (TH / s) ** (1 / 3))

def vcap(mb, a, b, R, s=2.0): return capsule(mb, a, b, V(R, s), s)
def vball(mb, c, R, s=2.0, neg=False): return ball(mb, c, V(R, s), s, neg)
def vell(mb, c, rot, ex, ey, ez, s=2.0, neg=False):
    m = max(ex, ey, ez); return ellip(mb, c, rot, ex / m, ey / m, ez / m, V(m, s), s, neg)

FAM['Eyes'] = family('Eyes', None)
M_EYE, b = new_mat('eye'); b.inputs['Base Color'].default_value = (0.02, 0.015, 0.012, 1); b.inputs['Roughness'].default_value = 0.08
FAM['Eyes'].materials.clear(); FAM['Eyes'].materials.append(M_EYE)
FACE_Y = BODY_DEPTH
SHO_Y = E('SHOY', 0.62)

def head_frame(F):
    nose, chin, lb_o, lb_i, rb_i, rb_o, m_l, m_r = [Vector(p) for p in F]
    brow = (lb_o + lb_i + rb_i + rb_o) / 4
    right = (rb_o - lb_o); right.y = 0; right.normalize()
    up = (brow - chin); up = (up - right * up.dot(right)).normalized()
    back = right.cross(up).normalized()
    if back.y < 0: back = -back
    R = Matrix((right, back, up)).transposed()
    return R, brow, chin, nose, (m_l + m_r) / 2, (brow - chin).length

def build(u):
    for mb in FAM.values(): mb.elements.clear()
    P = cat(POSE, u); F = cat(FACE, u)
    ls, rs, le, re = [Vector(p) for p in P[1:5]]
    ls.y = rs.y = SHO_Y
    R, brow, chin, nose, mouth, fh = head_frame(F)
    q = R.to_quaternion(); ax = lambda x, y, z: R @ Vector((x, y, z))
    sw = (ls - rs).length
    # ---------------- head
    hd = FAM['Head']
    hc = chin + ax(0, 0.55 * fh, 0.98 * fh)
    vell(hd, hc, q, 0.60 * fh, 0.72 * fh, 0.74 * fh)                                    # cranium
    vell(hd, chin + ax(0, 0.30 * fh, 0.30 * fh), q, 0.42 * fh, 0.46 * fh, 0.34 * fh, s=1.7)  # jaw + cheeks
    vball(hd, chin + ax(0, 0.06 * fh, 0.04 * fh), 0.15 * fh, s=1.7)                     # chin
    vcap(hd, brow + ax(0, -0.06 * fh, -0.18 * fh), nose + ax(0, -0.10 * fh, 0.02 * fh), 0.075 * fh, s=1.8)  # nose bridge
    vball(hd, nose + ax(0, -0.10 * fh, 0.0), 0.10 * fh, s=1.8)                          # nose tip
    for sd in (-1, 1):
        vell(hd, hc + ax(sd * 0.60 * fh, 0.05 * fh, -0.12 * fh), q, 0.06 * fh, 0.13 * fh, 0.19 * fh, s=1.8)  # ears
        eye = brow + ax(sd * 0.21 * fh, -0.02 * fh, -0.20 * fh)
        vell(hd, eye + ax(0, -0.07 * fh, 0.01 * fh), q, 0.12 * fh, 0.08 * fh, 0.075 * fh, s=2.2, neg=True)  # eye socket
        vball(FAM['Eyes'], eye + ax(0, 0.06 * fh, 0), 0.058 * fh, s=2.0)                  # eyeball
        vell(hd, eye + ax(0, -0.02 * fh, 0.065 * fh), q, 0.10 * fh, 0.05 * fh, 0.025 * fh, s=2.0)  # upper lid
        vell(hd, brow + ax(sd * 0.22 * fh, -0.10 * fh, -0.04 * fh), q, 0.17 * fh, 0.06 * fh, 0.05 * fh, s=1.8)  # brow ridge
    vell(hd, mouth + ax(0, -0.10 * fh, 0.01 * fh), q, 0.17 * fh, 0.06 * fh, 0.07 * fh, s=1.8)       # lips
    vcap(hd, mouth + ax(-0.13 * fh, -0.13 * fh, 0), mouth + ax(0.13 * fh, -0.13 * fh, 0), 0.010 * fh, s=3).use_negative = True
    # ---------------- hair
    hr = FAM['Hair']
    vell(hr, hc + ax(0, 0.05 * fh, 0.10 * fh), q, 0.64 * fh, 0.77 * fh, 0.72 * fh)
    vell(hr, hc + ax(0, -0.80 * fh, -0.15 * fh), q, 0.80 * fh, 0.40 * fh, 0.66 * fh, s=3, neg=True)
    vell(hr, hc + ax(0, -0.05 * fh, -0.80 * fh), q, 0.90 * fh, 0.90 * fh, 0.42 * fh, s=3, neg=True)
    # ---------------- neck + shirt
    sh = FAM['Shirt']
    mid = (ls + rs) / 2; tq = q_from_x(ls - rs)
    nb = mid + Vector((0, 0.02, 0.10 * sw))
    vcap(hd, nb + Vector((0, 0, -0.10)), chin + ax(0, 0.50 * fh, 0.12 * fh), 0.20 * fh * 1.0 + 0.03, s=1.8)
    vell(sh, mid + Vector((0, 0.02, -0.42 * sw)), tq, 0.64 * sw, 0.30 * sw, 0.52 * sw)      # chest
    vell(sh, mid + Vector((0, 0.04, -1.15 * sw)), tq, 0.50 * sw, 0.27 * sw, 0.70 * sw)      # waist
    vcap(sh, ls + Vector((0.04 * sw, 0, -0.06 * sw)), rs + Vector((-0.04 * sw, 0, -0.06 * sw)), 0.19 * sw, s=1.8)  # shoulder girdle
    vcap(sh, ls + Vector((-0.1 * sw, 0, 0.06 * sw)), rs + Vector((0.1 * sw, 0, 0.06 * sw)), 0.15 * sw)  # trapezius line
    vell(sh, nb + Vector((0, 0.04, -0.06 * sw)), tq, 0.30 * sw, 0.20 * sw, 0.12 * sw)       # collar
    for s_, o in ((ls, 1), (rs, -1)): vball(sh, s_ + Vector((o * 0.05 * sw, 0, -0.03 * sw)), 0.17 * sw)  # deltoids
    used = {'L': False, 'R': False}
    for (side, H), fam in zip(hands, ('HandA', 'HandB')):
        used[side] = True
        J = [Vector(p) for p in cat(H, u)]
        sho, elb = (ls, le) if side == 'L' else (rs, re)
        wr = J[0]
        elb = Vector((elb.x, (sho.y + wr.y) / 2 + 0.06, elb.z))
        vcap(sh, sho, elb, 0.125 * sw, s=1.8)
        cuff = wr + (elb - wr).normalized() * 0.16 * sw
        vcap(sh, elb, cuff, 0.105 * sw, s=1.8)
        vball(sh, cuff, 0.105 * sw, s=1.8)
        build_hand(FAM[fam], J, cuff)
    for side in ('L', 'R'):
        if used[side]: continue
        sho, elb = (ls, le) if side == 'L' else (rs, re)
        elb = Vector((elb.x, SHO_Y + 0.05, elb.z))
        vcap(sh, sho, elb, 0.125 * sw, s=1.8)
        vcap(sh, elb, elb + Vector((0.04 if side == 'L' else -0.04, -0.2, -0.9)), 0.105 * sw, s=1.8)
    return F, P

def build_hand(mb, J, cuff):
    L = (J[9] - J[0]).length; k = L / 0.42
    across = (J[5] - J[17]); along = ((J[9] + J[13]) / 2 - J[0])
    nrm = along.cross(across).normalized(); xa = across.normalized(); za = (along - xa * along.dot(xa)).normalized()
    Rm = Matrix((xa, nrm, za)).transposed()
    pc = (J[0] * 0.8 + J[5] + J[9] + J[13] + J[17] * 1.1) / 4.9
    vell(mb, pc + along * 0.04, Rm.to_quaternion(), across.length * 0.60, 0.065 * k, along.length * 0.52, s=1.7)
    vcap(mb, cuff, J[0], 0.068 * k, s=1.7)                                   # wrist
    vcap(mb, J[0] + (J[1] - J[0]) * 0.2, J[2], 0.055 * k, s=1.7)             # thenar pad
    rad = {1: .040, 2: .036, 3: .031, 5: .036, 6: .031, 7: .027, 9: .037, 10: .032, 11: .028,
           13: .035, 14: .030, 15: .026, 17: .031, 18: .026, 19: .023}
    for a, b in BONES:
        if a == 0 or (a, b) in ((5, 9), (9, 13), (13, 17)): continue
        vcap(mb, J[a], J[b], rad[a] * k, s=2.4)
    for t, r in zip(TIPS, (.028, .025, .026, .024, .021)): vball(mb, J[t], r * k, s=2.4)

# ---------------------------------------------------------------- overlay (tracking points + light trails)
O_J = emit('oj', (0.95, 0.82, 0.70), 3.0); O_T = emit('ot', (1.0, 0.25, 0.04), 7.0); O_B = emit('ob', (0.95, 0.82, 0.70), 1.6)
O_F = emit('of', (1.0, 0.45, 0.15), 3.0)
bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=1); SPH = bpy.context.object.data; bpy.data.objects.remove(bpy.context.object)
bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=1, depth=1); CYL = bpy.context.object.data; bpy.data.objects.remove(bpy.context.object)
def o_sphere(mat, r):
    me = SPH.copy(); me.materials.append(mat); ob = bpy.data.objects.new('s', me); OVL.objects.link(ob); ob.scale = (r, r, r); return ob
def o_cyl(mat, r):
    me = CYL.copy(); me.materials.append(mat); ob = bpy.data.objects.new('c', me); OVL.objects.link(ob); ob['r'] = r; return ob
def place(ob, a, b):
    a, b = Vector(a), Vector(b); d = b - a; ob.location = (a + b) / 2; ob.rotation_mode = 'QUATERNION'
    ob.rotation_quaternion = d.normalized().to_track_quat('Z', 'Y') if d.length > 1e-6 else Quaternion()
    ob.scale = (ob['r'], ob['r'], max(d.length, 1e-4))
OVJ = [[o_sphere(O_T if j in TIPS else O_J, 0.016 if j in TIPS else 0.011) for j in range(21)] for _ in hands]
OVB = [[o_cyl(O_B, 0.0035) for _ in BONES] for _ in hands]
OVF = [o_sphere(O_F, 0.012) for _ in range(8)]
TR = []
def tube(points, radius):
    import bmesh
    n = len(points); ring = 6; me = bpy.data.meshes.new('tr'); bm = bmesh.new(); vs = []
    for i, p in enumerate(points):
        p = Vector(p); tg = Vector(points[min(i + 1, n - 1)]) - Vector(points[max(i - 1, 0)])
        if tg.length < 1e-6: tg = Vector((0, 0, 1))
        tg.normalize(); a1 = tg.orthogonal().normalized(); a2 = tg.cross(a1); r = radius * (0.15 + 0.85 * i / (n - 1))
        vs.append([bm.verts.new(p + (a1 * math.cos(a) + a2 * math.sin(a)) * r) for a in [2 * math.pi * k / ring for k in range(ring)]])
    for i in range(n - 1):
        for k in range(ring): bm.faces.new((vs[i][k], vs[i][(k + 1) % ring], vs[i + 1][(k + 1) % ring], vs[i + 1][k]))
    bm.to_mesh(me); bm.free()
    at = me.attributes.new('t', 'FLOAT', 'POINT'); at.data.foreach_set('value', [i / (n - 1) for i in range(n) for _ in range(ring)])
    me.materials.append(M_TR); ob = bpy.data.objects.new('tr', me); OVL.objects.link(ob); return ob
M_TR = bpy.data.materials.new('trail'); M_TR.use_nodes = True; nt = M_TR.node_tree; nt.nodes.clear()
o = nt.nodes.new('ShaderNodeOutputMaterial'); em = nt.nodes.new('ShaderNodeEmission'); em.inputs[0].default_value = (1, .25, .04, 1)
at = nt.nodes.new('ShaderNodeAttribute'); at.attribute_name = 't'; pw = nt.nodes.new('ShaderNodeMath'); pw.operation = 'POWER'; pw.inputs[1].default_value = 2.0
ml = nt.nodes.new('ShaderNodeMath'); ml.operation = 'MULTIPLY'; ml.inputs[1].default_value = 6.0
tr = nt.nodes.new('ShaderNodeBsdfTransparent'); mx = nt.nodes.new('ShaderNodeMixShader')
nt.links.new(at.outputs['Fac'], pw.inputs[0]); nt.links.new(pw.outputs[0], ml.inputs[0]); nt.links.new(ml.outputs[0], em.inputs[1])
nt.links.new(pw.outputs[0], mx.inputs[0]); nt.links.new(tr.outputs[0], mx.inputs[1]); nt.links.new(em.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], o.inputs[0])

def overlay(u, F):
    for (side, H), js, bs in zip(hands, OVJ, OVB):
        J = cat(H, u)
        for j, ob in enumerate(js): ob.location = J[j] + np.array([0, -0.06, 0])
        for (a, b), ob in zip(BONES, bs): place(ob, J[a] + np.array([0, -0.06, 0]), J[b] + np.array([0, -0.06, 0]))
    for ob, p in zip(OVF, F): ob.location = Vector(p) + Vector((0, -0.12, 0))
    for ob in TR: me = ob.data; bpy.data.objects.remove(ob); bpy.data.meshes.remove(me)
    TR.clear()
    us = np.arange(max(0, u - 9), u + 1e-6, 0.25)
    if len(us) >= 3:
        for side, H in hands:
            for tip in TIPS:
                pts = np.array([cat(H, x)[tip] for x in us]) + np.array([0, -0.06, 0])
                TR.append(tube(pts, 0.012))

# ---------------------------------------------------------------- environment: dusk glow, dust, lights
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
w.node_tree.nodes['Background'].inputs[0].default_value = (0.004, 0.0028, 0.0022, 1)
def glow_plane(loc, size, strength):
    bpy.ops.mesh.primitive_plane_add(size=size, location=loc, rotation=(math.radians(90), 0, 0)); g = bpy.context.object
    for c in g.users_collection: c.objects.unlink(g)
    ENV.objects.link(g)
    m = bpy.data.materials.new('glow'); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    o = nt.nodes.new('ShaderNodeOutputMaterial'); em = nt.nodes.new('ShaderNodeEmission'); tc = nt.nodes.new('ShaderNodeTexCoord')
    gr = nt.nodes.new('ShaderNodeTexGradient'); gr.gradient_type = 'SPHERICAL'; mp = nt.nodes.new('ShaderNodeMapping')
    mp.inputs['Location'].default_value = (-1, -1, 0); mp.inputs['Scale'].default_value = (2, 2, 2)
    nt.links.new(tc.outputs['UV'], mp.inputs[0]); nt.links.new(mp.outputs[0], gr.inputs[0])
    pw = nt.nodes.new('ShaderNodeMath'); pw.operation = 'POWER'; pw.inputs[1].default_value = 3.0; nt.links.new(gr.outputs['Fac'], pw.inputs[0])
    cr = nt.nodes.new('ShaderNodeValToRGB'); nt.links.new(pw.outputs[0], cr.inputs[0])
    cr.color_ramp.elements[0].color = (0, 0, 0, 1); cr.color_ramp.elements[1].color = (1.0, 0.32, 0.07, 1)
    nt.links.new(cr.outputs[0], em.inputs[0]); em.inputs[1].default_value = strength; nt.links.new(em.outputs[0], o.inputs[0])
    g.data.materials.append(m); g.visible_shadow = False; return g

def light(name, typ, loc, target, energy, col, size):
    ld = bpy.data.lights.new(name, typ); ld.energy = energy; ld.color = col
    if typ == 'AREA': ld.size = size
    ob = bpy.data.objects.new(name, ld); ENV.objects.link(ob); ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler(); return ob

# ---------------------------------------------------------------- camera framing
allp = [FACE.reshape(-1, 3), POSE[:, 1:3].reshape(-1, 3)] + [H.reshape(-1, 3) for _, H in hands]
A = np.concatenate(allp)
x0, x1 = A[:, 0].min() - 0.35, A[:, 0].max() + 0.35
z1 = max(A[:, 2].max(), FACE[..., 2].max() + 0.45) + 0.12
z0 = POSE[:, 1:3, 2].mean() - E('BELOW', 1.25)
C = Vector(((x0 + x1) / 2, BODY_DEPTH, (z0 + z1) / 2))
aspect = sc.render.resolution_x / sc.render.resolution_y
cam_d = bpy.data.cameras.new('cam'); cam_d.lens = 85; cam_d.sensor_fit = 'VERTICAL'; cam_d.sensor_height = 24
cam = bpy.data.objects.new('cam', cam_d); sc.collection.objects.link(cam); sc.camera = cam
fov_h = (z1 - z0) * E('FIT', 1.04); fov_w = (x1 - x0) * E('FIT', 1.04) / aspect
DIST = max(fov_h, fov_w) / 2 / (12 / 85)
cam_d.dof.use_dof = True; cam_d.dof.aperture_fstop = E('FSTOP', 4.0); cam_d.dof.focus_distance = DIST
def aim(az):
    a = math.radians(az); cam.location = C + Vector((math.sin(a) * DIST, -math.cos(a) * DIST, E('CAMH', 0.15)))
    cam.rotation_euler = (C - cam.location).to_track_quat('-Z', 'Y').to_euler()

span = max(x1 - x0, z1 - z0)
glow_plane((C.x + 0.4, C.y + 9, z0 + 0.6), 22, E('GLOW', 0.09))
rnd = random.Random(4)
M_D = emit('dust', (1.0, 0.52, 0.22), 2.0)
for _ in range(120):
    p = C + Vector((rnd.gauss(0, span * .5), rnd.uniform(0.8, 6), rnd.gauss(0, span * .45)))
    me = SPH.copy(); me.materials.append(M_D); ob = bpy.data.objects.new('d', me); ENV.objects.link(ob); ob.location = p
    r = rnd.uniform(0.004, 0.012); ob.scale = (r, r, r)
light('key', 'AREA', C + Vector((-2.6, -3.2, 1.8)), C, E('KEY', 150), (1.0, 0.86, 0.74), 2.5)
light('rimR', 'AREA', C + Vector((2.4, 2.8, 0.9)), C + Vector((0, 0, 0.4)), E('RIM', 1100), (1.0, 0.42, 0.12), 1.6)
light('rimL', 'AREA', C + Vector((-2.6, 2.6, 0.4)), C, E('RIM', 1100) * 0.45, (1.0, 0.5, 0.2), 1.4)
light('fill', 'AREA', C + Vector((0.5, -3.5, -1.6)), C, E('FILL', 40), (1.0, 0.55, 0.3), 3)

# ---------------------------------------------------------------- render passes
def render_pair(u, az, tag):
    F, P = build(u)
    overlay(u, F)
    aim(az)
    # pass A: the figure in its world
    FIG.hide_render = False; ENV.hide_render = False; OVL.hide_render = True
    sc.render.film_transparent = False; sc.cycles.samples = int(E('SAMPLES', 128))
    sc.render.filepath = os.path.join(OUT, f'fig{tag}.png'); bpy.ops.render.render(write_still=True)
    # pass B: tracking overlay alone, on transparent
    FIG.hide_render = True; ENV.hide_render = True; OVL.hide_render = False
    sc.render.film_transparent = True; sc.cycles.samples = 24
    sc.render.filepath = os.path.join(OUT, f'ovl{tag}.png'); bpy.ops.render.render(write_still=True)

if MODE == 'still':
    render_pair(FRAC * 29, E('AZ', -6), '')
else:
    N = int(E('N', 60))
    for i in range(N):
        fr = i / (N - 1)
        render_pair(fr * 29, -9 + 18 * fr, f'_{i:03d}')
print('DONE')
