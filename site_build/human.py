# Realistic MPFB human, retargeted frame by frame from a real Ichara recording.
# blender -b -P human.py -- MODE SIGN OUTDIR [frac]
import bpy, json, sys, os, math, random, glob
import numpy as np
from mathutils import Vector, Matrix, Quaternion
from bl_ext.user_default.mpfb.services.humanservice import HumanService

argv = sys.argv[sys.argv.index('--') + 1:]
MODE, SIGN, OUT = argv[0], argv[1], argv[2]
FRAC = float(argv[3]) if len(argv) > 3 else 0.6
E = lambda k, d: float(os.environ.get(k, d))
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)
D = json.load(open(os.path.join(HERE, 'signs.json')))[SIGN]
ASSETS = os.environ.get('MHASSETS', '')

# ------------------------------------------------------------------ data (X right, Y depth, Z up), per-frame shoulder rescale
def W(p, depth): return np.stack([p[..., 0], depth, -p[..., 1]], -1)
POSE = W(np.array(D['pose']), np.zeros((30, 5)))
FACE = W(np.array(D['face']), np.zeros((30, 8)))
hands = []
for h in D['hands']:
    if sum(h['present']) < 15: continue
    a = np.array(h['xyz']); hands.append((h['side'], W(a, (a[..., 2] - a[:, :1, 2]) * 0.8)))
sw = np.linalg.norm(POSE[:, 1, [0, 2]] - POSE[:, 2, [0, 2]], axis=1)
ref = np.median(sw[sw > 0.9]) if (sw > 0.9).any() else sw.max()
cen = (POSE[:, 1] + POSE[:, 2]) / 2
def fix(A, depth=False):
    A = A.copy()
    for t in range(30):
        k = ref / max(sw[t], 1e-3)
        A[t, :, 0] = cen[t, 0] + (A[t, :, 0] - cen[t, 0]) * k
        A[t, :, 2] = cen[t, 2] + (A[t, :, 2] - cen[t, 2]) * k
        if depth: A[t, :, 1] *= k
    return A
POSE, FACE = fix(POSE), fix(FACE)
hands = [(s, fix(H, True)) for s, H in hands]
# the tracker's left/right label can be wrong (mirrored webcam): attach each hand to the nearer shoulder
def _side(H):
    wx = H[:, 0, 0].mean(); return 'L' if abs(wx - POSE[:, 1, 0].mean()) < abs(wx - POSE[:, 2, 0].mean()) else 'R'
hands = [(_side(H), H) for _, H in hands]
print('SIDES', [s for s, _ in hands])
CEN = (POSE[:, 1] + POSE[:, 2]) / 2

def cat(arr, u):
    i = int(math.floor(u)); t = u - i
    p = lambda k: arr[min(max(k, 0), 29)]
    p0, p1, p2, p3 = p(i - 1), p(i), p(i + 1), p(i + 2)
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)

# ------------------------------------------------------------------ scene + human
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = 'CYCLES'
pr = bpy.context.preferences.addons['cycles'].preferences
pr.compute_device_type = 'OPTIX'; pr.get_devices()
for dv in pr.devices: dv.use = dv.type != 'CPU'
sc.cycles.device = 'GPU'; sc.cycles.use_denoising = True
try: sc.cycles.denoiser = 'OPTIX'
except Exception: pass
sc.view_settings.view_transform = 'AgX'
for lk in ('AgX - Punchy', 'Punchy'):
    try: sc.view_settings.look = lk; break
    except Exception: pass
sc.render.resolution_x = int(E('W', 960)); sc.render.resolution_y = int(E('H', 1080)); sc.render.resolution_percentage = 100

bm = HumanService.create_human(macro_detail_dict={"gender": 1.0, "age": E('AGE', 0.42), "muscle": 0.62, "weight": 0.48,
    "height": 0.55, "proportions": 0.7, "race": {"african": 0.22, "asian": 0.03, "caucasian": 0.75}})
if os.environ.get('NEUTRAL'):      # relax the resting frown of the base mesh; still a neutral face
    from bl_ext.user_default.mpfb.services.targetservice import TargetService
    import bl_ext.user_default.mpfb as _m
    TD = os.path.join(os.path.dirname(_m.__file__), 'data', 'targets')
    for f, wt in (('eyebrows/eyebrows-angle-up', E('BANG', 0.8)), ('eyebrows/eyebrows-trans-up', 0.35), ('mouth/mouth-angles-up', 0.35)):
        TargetService.load_target(bm, os.path.join(TD, f + '.target.gz'), weight=wt)
rig = HumanService.add_builtin_rig(bm, "game_engine")

def find(pattern):
    if not ASSETS: return None
    r = sorted(glob.glob(os.path.join(ASSETS, '**', pattern), recursive=True)); return r[0] if r else None
LOADED = []
def try_asset(pattern, kind, subdiv=1):
    f = find(pattern)
    if not f: print('ASSET MISSING', pattern); return
    try:
        HumanService.add_mhclo_asset(f, bm, asset_type=kind, subdiv_levels=subdiv, material_type="MAKESKIN"); LOADED.append(os.path.basename(f))
    except Exception as e: print('ASSET FAIL', pattern, e)
if ASSETS:
    sk = find(os.environ.get('SKIN', '*middleage_lightskinned_male*.mhmat')) or find('*young_lightskinned_male*.mhmat') or find('*male*.mhmat')
    if sk:
        try: HumanService.set_character_skin(sk, bm, skin_type="ENHANCED_SSS"); LOADED.append(os.path.basename(sk))
        except Exception as e: print('SKIN FAIL', e)
    try_asset(os.environ.get('EYES', 'brown.mhclo') if False else '*high-poly*.mhclo', 'Eyes', 0)
    try_asset(os.environ.get('BROW', 'eyebrow001.mhclo'), 'Eyebrows', 0)
    try_asset('*eyelashes01*.mhclo', 'Eyelashes', 0)
    try_asset(os.environ.get('HAIR', '*short02*.mhclo'), 'Hair', 0)
    try_asset(os.environ.get('CLOTH', '*male_casualsuit04*.mhclo'), 'Clothes', 1)
print('LOADED', LOADED)

def grade(obj_filter, sat, val, hue=0.5):
    for ob in bpy.data.objects:
        if ob.type != 'MESH' or not obj_filter(ob): continue
        for slot in ob.material_slots:
            m = slot.material
            if not m or not m.use_nodes or m.get('graded'): continue
            nt = m.node_tree
            def walk(tree):
                for n in list(tree.nodes):
                    if n.type == 'GROUP' and n.node_tree: walk(n.node_tree)
                    if n.type == 'TEX_IMAGE' and n.image and any(k in n.image.name.lower() for k in ('diffuse', 'albedo', 'color', 'litsphere')) and 'normal' not in n.image.name.lower():
                        outs = [l for l in tree.links if l.from_node == n and l.from_socket.name == 'Color']
                        if not outs: continue
                        hs = tree.nodes.new('ShaderNodeHueSaturation'); hs.inputs['Hue'].default_value = hue
                        hs.inputs['Saturation'].default_value = sat; hs.inputs['Value'].default_value = val
                        tree.links.new(n.outputs['Color'], hs.inputs['Color'])
                        for l in outs: tree.links.new(hs.outputs['Color'], l.to_socket)
            walk(nt); m['graded'] = True
            print('GRADED', ob.name, m.name)
def flat_cloth(col):
    for ob in bpy.data.objects:
        if ob.type != 'MESH' or 'suit' not in ob.name.lower(): continue
        for slot in ob.material_slots:
            m = slot.material
            if not m or not m.use_nodes: continue
            def walk(tree):
                for n in list(tree.nodes):
                    if n.type == 'GROUP' and n.node_tree: walk(n.node_tree)
                    if n.type == 'TEX_IMAGE' and n.image and 'normal' not in n.image.name.lower() and 'bump' not in n.image.name.lower():
                        outs = [l for l in tree.links if l.from_node == n and l.from_socket.name == 'Color']
                        if not outs: continue
                        rgb = tree.nodes.new('ShaderNodeRGB'); rgb.outputs[0].default_value = (*col, 1)
                        for l in outs: tree.links.new(rgb.outputs[0], l.to_socket)
                        print('FLAT', ob.name, n.image.name)
            walk(m.node_tree)
            for n in m.node_tree.nodes:
                if n.type == 'BSDF_PRINCIPLED':
                    n.inputs['Roughness'].default_value = 0.9
                    if 'Sheen Weight' in n.inputs: n.inputs['Sheen Weight'].default_value = 0.8
flat_cloth((E('CR', 0.030), E('CG', 0.026), E('CB', 0.024)))
for m in bm.modifiers:
    if m.type == 'SUBSURF': m.render_levels = 2

FIG = bpy.data.collections.new('fig'); sc.collection.children.link(FIG)
for ob in list(sc.collection.objects):
    if ob.type in ('MESH', 'ARMATURE'):
        sc.collection.objects.unlink(ob); FIG.objects.link(ob)
        for c in list(ob.children): pass
for ob in bpy.data.objects:
    if ob.type == 'MESH' and ob.name not in FIG.objects and ob.users_collection and ob.users_collection[0] == sc.collection:
        sc.collection.objects.unlink(ob); FIG.objects.link(ob)

# ------------------------------------------------------------------ retargeting
P = rig.pose.bones; Rb = rig.data.bones
def rest(name): return rig.matrix_world @ Rb[name].head_local, rig.matrix_world @ Rb[name].tail_local
HC = (rest('upperarm_l')[0] + rest('upperarm_r')[0]) / 2
HSW = (rest('upperarm_l')[0] - rest('upperarm_r')[0]).length
K = HSW / ref
FRONT = E('FRONT', -0.20)                      # how far in front of the shoulders the hands live
FINGERS = {'thumb': (1, 2, 3, 4), 'index': (5, 6, 7, 8), 'middle': (9, 10, 11, 12), 'ring': (13, 14, 15, 16), 'pinky': (17, 18, 19, 20)}

def M2(p, t, depth):
    c = CEN[int(round(t))] if False else cat(CEN[:, None, :], t)[0]
    kp = K * E('KPOS', 0.85)
    return Vector((HC.x + (p[0] - c[0]) * kp, HC.y + depth, HC.z + (p[2] - c[2]) * kp))

def frame(y, x):
    y = y.normalized(); x = (x - y * x.dot(y)).normalized(); z = x.cross(y)
    return Matrix((x, y, z)).transposed()
REST_A = {b.name: (rig.matrix_world @ b.matrix_local).to_3x3().normalized() for b in Rb}

def set_bone(name, R3, head=None):
    """give pose bone `name` the armature-space orientation R3 (3x3), keep its head where its parent puts it"""
    pb = P[name]
    bpy.context.view_layer.update()
    h = (rig.matrix_world @ pb.matrix).translation if head is None else head
    M = R3.to_4x4(); M.translation = h
    pb.matrix = rig.matrix_world.inverted() @ M

def aim(name, y_world, sec_world, sec_rest):
    """rotate bone so its axis points along y_world, with rest-space secondary vector sec_rest mapped onto sec_world"""
    r = REST_A[name]
    y0 = r.col[1]
    F0 = frame(y0, sec_rest); F1 = frame(y_world, sec_world)
    set_bone(name, (F1 @ F0.transposed()) @ r)

def palm_rest(side):
    s = side.lower()
    w = rest('hand_' + s)[0]; mi = rest('middle_01_' + s)[0]; ix = rest('index_01_' + s)[0]; pk = rest('pinky_01_' + s)[0]
    return (mi - w), (ix - pk)

def pose_arm(side, J, t, elbow_hint):
    s = side.lower()
    S = (rig.matrix_world @ P['upperarm_' + s].matrix).translation if False else rest('upperarm_' + s)[0]
    a = (rest('upperarm_' + s)[1] - rest('upperarm_' + s)[0]).length
    b = (rest('lowerarm_' + s)[1] - rest('lowerarm_' + s)[0]).length
    # wrist target from the data, a little in front of the body
    Wt = M2(J[0], t, FRONT)
    d = Wt - S
    if d.length > 0.97 * (a + b): Wt = S + d.normalized() * 0.97 * (a + b); d = Wt - S
    L = d.length; u = d / L
    x = (a * a - b * b + L * L) / (2 * L); hgt = math.sqrt(max(a * a - x * x, 1e-6))
    pole = M2(elbow_hint, t, 0.12) - S
    v = (pole - u * pole.dot(u))
    if v.length < 1e-4: v = Vector((0, 0.3, -1))
    v.normalize()
    Eb = S + u * x + v * hgt
    # swing-only arms: the upper arm swings from rest, the forearm follows it and only bends (no artificial twist)
    ru, rf = REST_A['upperarm_' + s], REST_A['lowerarm_' + s]
    Qu = ru.col[1].rotation_difference(Eb - S)
    Qf = (Qu @ rf.col[1]).rotation_difference(Wt - Eb) @ Qu
    # hand: full orientation from the palm
    ydat = Vector(J[9]) - Vector(J[0]); xdat = Vector(J[5]) - Vector(J[17])
    ydat = Vector((ydat.x * K, ydat.y * K, ydat.z * K)); xdat = Vector((xdat.x * K, xdat.y * K, xdat.z * K))
    y0, x0 = palm_rest(side)
    F0 = frame(y0, x0); F1 = frame(ydat, xdat); Rh = F1 @ F0.transposed()
    # share the wrist twist: turn the forearm half-way towards the hand about its own axis, as radius and ulna do
    ax = (Wt - Eb).normalized(); rel = Rh.to_quaternion() @ Qf.inverted()
    tw = 2 * math.atan2(Vector((rel.x, rel.y, rel.z)).dot(ax), rel.w)
    tw = (tw + math.pi) % (2 * math.pi) - math.pi
    Qf = Quaternion(ax, tw * E('TWIST', 0.5)) @ Qf
    set_bone('upperarm_' + s, Qu.to_matrix() @ ru); set_bone('lowerarm_' + s, Qf.to_matrix() @ rf)
    set_bone('hand_' + s, Rh @ REST_A['hand_' + s])
    nrm_rest = F0.col[2]; nrm_dat = F1.col[2]
    for fin, idx in FINGERS.items():
        for seg in range(3):
            a_, b_ = idx[seg], idx[seg + 1]
            dv = Vector(J[b_]) - Vector(J[a_]); dv = Vector((dv.x, dv.y, dv.z))
            name = f'{fin}_0{seg + 1}_{s}'
            aim(name, dv, nrm_dat, nrm_rest)

def rest_arm(side):
    s = side.lower(); sg = 1 if s == 'l' else -1
    aim('upperarm_' + s, Vector((sg * 0.18, 0.02, -1)), Vector((0, -1, 0)), REST_A['upperarm_' + s].col[2])
    aim('lowerarm_' + s, Vector((sg * 0.12, -0.35, -1)), Vector((0, -1, 0)), REST_A['lowerarm_' + s].col[2])

def pose_head(F):
    nose, chin, lbo, lbi, rbi, rbo, ml, mr = [Vector(p) for p in F]
    brow = (lbo + lbi + rbi + rbo) / 4
    right = (rbo - lbo); right.y = 0
    up = brow - chin; up.y = 0
    # yaw from where the nose sits between the brows; pitch from nose height between brow and chin
    half = max((rbo - lbo).length / 2, 1e-3)
    yaw = max(-0.6, min(0.6, (nose.x - (lbi.x + rbi.x) / 2) / half * 0.55))
    fwd = Quaternion(up.normalized(), -yaw) @ Vector((0, -1, 0))
    up_r = REST_A['head'].col[1]
    R = frame(up, right) @ frame(Vector((0, 0, 1)), Vector((1, 0, 0))).transposed()
    R = Quaternion(up.normalized(), -yaw).to_matrix() @ R
    q = R.to_quaternion()
    neck = Quaternion().slerp(q, 0.45)
    set_bone('neck_01', neck.to_matrix() @ REST_A['neck_01'])
    set_bone('head', R @ REST_A['head'])

def pose_all(u):
    for pb in P: pb.matrix_basis = Matrix()
    bpy.context.view_layer.update()
    F = cat(FACE, u); Pp = cat(POSE, u)
    pose_head(F)
    used = set()
    for side, H in hands:
        J = cat(H, u); used.add(side)
        pose_arm(side, J, u, Pp[3] if side == 'L' else Pp[4])
    for side in ('L', 'R'):
        if side not in used: rest_arm(side)
    bpy.context.view_layer.update()

# ------------------------------------------------------------------ overlay: tracked joints on the real fingers
def emit(name, col, s):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    o = nt.nodes.new('ShaderNodeOutputMaterial'); e = nt.nodes.new('ShaderNodeEmission')
    e.inputs[0].default_value = (*col, 1); e.inputs[1].default_value = s; nt.links.new(e.outputs[0], o.inputs[0]); return m
OVL = bpy.data.collections.new('ovl'); sc.collection.children.link(OVL)
ENV = bpy.data.collections.new('env'); sc.collection.children.link(ENV)
O_J = emit('oj', (0.95, 0.82, 0.70), 3.0); O_T = emit('ot', (1.0, 0.25, 0.04), 7.0); O_B = emit('ob', (0.95, 0.82, 0.70), 1.4)
bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=8, radius=1); SPH = bpy.context.object.data; bpy.data.objects.remove(bpy.context.object)
bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=1, depth=1); CYL = bpy.context.object.data; bpy.data.objects.remove(bpy.context.object)
def o_obj(mesh, mat, coll):
    me = mesh.copy(); me.materials.append(mat); ob = bpy.data.objects.new('o', me); coll.objects.link(ob); return ob
def place(ob, a, b, r):
    d = b - a; ob.location = (a + b) / 2; ob.rotation_mode = 'QUATERNION'
    ob.rotation_quaternion = d.normalized().to_track_quat('Z', 'Y') if d.length > 1e-6 else Quaternion(); ob.scale = (r, r, max(d.length, 1e-5))
CHAIN = [('hand', None)] + [(f'{f}_0{i}', None) for f in FINGERS for i in (1, 2, 3)]
def joint_points(s):
    pts = {0: (rig.matrix_world @ P['hand_' + s].matrix).translation}
    for f, idx in FINGERS.items():
        for i in range(3):
            pb = P[f'{f}_0{i + 1}_{s}']
            pts[idx[i]] = (rig.matrix_world @ pb.matrix).translation
            if i == 2: pts[idx[3]] = rig.matrix_world @ pb.tail
    return pts
BONES = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(0,17),(17,18),(18,19),(19,20)]
TIPS = [4, 8, 12, 16, 20]
OJ = {s: [o_obj(SPH, O_T if j in TIPS else O_J, OVL) for j in range(21)] for s in ('l', 'r')}
OB = {s: [o_obj(CYL, O_B, OVL) for _ in BONES] for s in ('l', 'r')}
HIST = {s: [] for s in ('l', 'r')}
TRS = []
M_TR = bpy.data.materials.new('trail'); M_TR.use_nodes = True; nt = M_TR.node_tree; nt.nodes.clear()
o = nt.nodes.new('ShaderNodeOutputMaterial'); em = nt.nodes.new('ShaderNodeEmission'); em.inputs[0].default_value = (1, .25, .04, 1)
at = nt.nodes.new('ShaderNodeAttribute'); at.attribute_name = 't'; pw = nt.nodes.new('ShaderNodeMath'); pw.operation = 'POWER'; pw.inputs[1].default_value = 2.0
ml = nt.nodes.new('ShaderNodeMath'); ml.operation = 'MULTIPLY'; ml.inputs[1].default_value = 6.0
tr = nt.nodes.new('ShaderNodeBsdfTransparent'); mx = nt.nodes.new('ShaderNodeMixShader')
for a_, b_ in ((at.outputs['Fac'], pw.inputs[0]), (pw.outputs[0], ml.inputs[0]), (ml.outputs[0], em.inputs[1]), (pw.outputs[0], mx.inputs[0]), (tr.outputs[0], mx.inputs[1]), (em.outputs[0], mx.inputs[2]), (mx.outputs[0], o.inputs[0])): nt.links.new(a_, b_)
def tube(points, radius):
    import bmesh
    n = len(points); ring = 6; me = bpy.data.meshes.new('tr'); bmm = bmesh.new(); vs = []
    for i, p in enumerate(points):
        tg = points[min(i + 1, n - 1)] - points[max(i - 1, 0)]
        if tg.length < 1e-7: tg = Vector((0, 0, 1))
        tg.normalize(); a1 = tg.orthogonal().normalized(); a2 = tg.cross(a1); r = radius * (0.15 + 0.85 * i / (n - 1))
        vs.append([bmm.verts.new(p + (a1 * math.cos(a) + a2 * math.sin(a)) * r) for a in [2 * math.pi * k / ring for k in range(ring)]])
    for i in range(n - 1):
        for k in range(ring): bmm.faces.new((vs[i][k], vs[i][(k + 1) % ring], vs[i + 1][(k + 1) % ring], vs[i + 1][k]))
    bmm.to_mesh(me); bmm.free()
    at = me.attributes.new('t', 'FLOAT', 'POINT'); at.data.foreach_set('value', [i / (n - 1) for i in range(n) for _ in range(ring)])
    me.materials.append(M_TR); ob = bpy.data.objects.new('tr', me); OVL.objects.link(ob); return ob
ACTIVE = sorted({s.lower() for s, _ in hands})
def overlay(push=0.012):
    for s in ('l', 'r'):
        vis = s in ACTIVE
        for ob in OJ[s] + OB[s]: ob.hide_render = not vis
        if not vis: continue
        pts = joint_points(s); off = Vector((0, -push, 0))
        for j, ob in enumerate(OJ[s]): ob.location = pts[j] + off; r = 0.0042 if j in TIPS else 0.003; ob.scale = (r, r, r)
        for (a_, b_), ob in zip(BONES, OB[s]): place(ob, pts[a_] + off, pts[b_] + off, 0.0011)
        HIST[s].append([pts[t] + off for t in TIPS]); HIST[s] = HIST[s][-int(E('TRAILN', 18)):]
    for ob in TRS: me = ob.data; bpy.data.objects.remove(ob); bpy.data.meshes.remove(me)
    TRS.clear()
    for s in ACTIVE:
        if len(HIST[s]) >= 3:
            for k in range(5): TRS.append(tube([h[k] for h in HIST[s]], 0.0032))

# ------------------------------------------------------------------ environment
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
w.node_tree.nodes['Background'].inputs[0].default_value = (0.004, 0.0028, 0.0022, 1)
CT = Vector((E('CX', 0.0), -0.05, E('CZ', 1.52)))
def light(name, typ, loc, target, energy, col, size):
    ld = bpy.data.lights.new(name, typ); ld.energy = energy; ld.color = col
    if typ == 'AREA': ld.size = size
    ob = bpy.data.objects.new(name, ld); ENV.objects.link(ob); ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler(); return ob
light('key', 'AREA', CT + Vector((-1.6, -2.0, 0.9)), CT, E('KEY', 90), (1.0, 0.88, 0.78), 1.4)
light('rimR', 'AREA', CT + Vector((1.4, 1.5, 0.5)), CT + Vector((0, 0, 0.15)), E('RIM', 260), (1.0, 0.42, 0.12), 0.9)
light('rimL', 'AREA', CT + Vector((-1.5, 1.4, 0.3)), CT, E('RIM', 260) * 0.5, (1.0, 0.5, 0.2), 0.8)
light('fill', 'AREA', CT + Vector((0.4, -2.2, -0.9)), CT, E('FILL', 18), (1.0, 0.6, 0.35), 2)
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
glow_plane(CT + Vector((0.25, 4.5, -0.35)), 9, E('GLOW', 0.10))
rnd = random.Random(4); M_D = emit('dust', (1.0, 0.52, 0.22), 2.0)
for _ in range(110):
    p = CT + Vector((rnd.gauss(0, .5), rnd.uniform(0.4, 3.5), rnd.gauss(0, .45)))
    ob = o_obj(SPH, M_D, ENV); ob.location = p; r = rnd.uniform(0.0018, 0.005); ob.scale = (r, r, r)

cam_d = bpy.data.cameras.new('cam'); cam_d.lens = E('LENS', 85); cam_d.sensor_fit = 'VERTICAL'; cam_d.sensor_height = 24
cam = bpy.data.objects.new('cam', cam_d); sc.collection.objects.link(cam); sc.camera = cam
DIST = E('DIST', 3.1)
cam_d.dof.use_dof = True; cam_d.dof.aperture_fstop = E('FSTOP', 2.8); cam_d.dof.focus_distance = DIST - 0.1
def aim_cam(az):
    a = math.radians(az); cam.location = CT + Vector((math.sin(a) * DIST, -math.cos(a) * DIST, E('CAMH', 0.05)))
    cam.rotation_euler = (CT - cam.location).to_track_quat('-Z', 'Y').to_euler()

def render_pair(tag):
    FIG.hide_render = False; ENV.hide_render = False; OVL.hide_render = True
    sc.render.film_transparent = False; sc.cycles.samples = int(E('SAMPLES', 128))
    sc.render.filepath = os.path.join(OUT, f'fig{tag}.png'); bpy.ops.render.render(write_still=True)
    FIG.hide_render = True; ENV.hide_render = True; OVL.hide_render = False
    sc.render.film_transparent = True; sc.cycles.samples = 16
    sc.render.filepath = os.path.join(OUT, f'ovl{tag}.png'); bpy.ops.render.render(write_still=True)
    FIG.hide_render = False

if MODE == 'still':
    u = FRAC * 29
    for k in range(10, -1, -1): pose_all(max(0, u - k * 0.35)); overlay()
    aim_cam(E('AZ', -6)); render_pair('')
    if os.environ.get('SAVEBLEND'): bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, 'scene.blend'))
elif MODE in ('cut', 'cut1'):
    # cut-outs for the light "dictionary" site: transparent film, daylight, fixed camera, joints exported as 2D
    from bpy_extras.object_utils import world_to_camera_view
    for ob in list(ENV.objects):
        if ob.type == 'MESH': bpy.data.objects.remove(ob)
    bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (0.90, 0.95, 1.0, 1); bg.inputs[1].default_value = E('AMB', 0.55)
    L = {o.name: o for o in ENV.objects}
    L['key'].data.energy = E('KEY', 120); L['key'].data.color = (1.0, 0.95, 0.88); L['key'].data.size = 1.8
    L['fill'].data.energy = E('FILL', 14); L['fill'].data.color = (0.93, 0.97, 1.0)
    for n in ('rimR', 'rimL'): L[n].data.energy = E('RIMC', 45); L[n].data.color = (1.0, 0.97, 0.92)
    cam_d.dof.use_dof = False; aim_cam(0)
    sc.render.film_transparent = True; sc.render.image_settings.color_mode = 'RGBA'
    sc.cycles.samples = int(E('SAMPLES', 96)); OVL.hide_render = True
    DEPTH = bpy.data.materials.new('depth'); DEPTH.use_nodes = True; nt = DEPTH.node_tree; nt.nodes.clear()
    cdn = nt.nodes.new('ShaderNodeCameraData'); mr = nt.nodes.new('ShaderNodeMapRange'); emi = nt.nodes.new('ShaderNodeEmission'); mo = nt.nodes.new('ShaderNodeOutputMaterial')
    mr.inputs['From Min'].default_value = DIST - 0.75; mr.inputs['From Max'].default_value = DIST + 0.45
    nt.links.new(cdn.outputs['View Distance'], mr.inputs['Value']); nt.links.new(mr.outputs['Result'], emi.inputs['Color']); nt.links.new(emi.outputs[0], mo.inputs[0])
    out = []
    todo = [int(round(FRAC * 29))] if MODE == 'cut1' else range(30)
    for i in todo:
        pose_all(float(i)); bpy.context.view_layer.update()
        fr = {}
        for sd in ACTIVE:
            pts = joint_points(sd)
            fr[sd] = [[round(c, 4) for c in (lambda v: (v.x, 1 - v.y))(world_to_camera_view(sc, cam, pts[j]))] for j in range(21)]
        out.append(fr)
        sc.render.filepath = os.path.join(OUT, f'{i:02d}.png'); bpy.ops.render.render(write_still=True)
        # depth pass (flat emission by camera distance) so overlaps can be outlined
        vl = bpy.context.view_layer; keep = (sc.cycles.samples, sc.view_settings.view_transform, sc.view_settings.look)
        vl.material_override = DEPTH; sc.cycles.samples = 4; sc.cycles.use_denoising = False
        sc.view_settings.look = 'None'; sc.view_settings.view_transform = 'Raw'
        sc.render.filepath = os.path.join(OUT, f'd{i:02d}.png'); bpy.ops.render.render(write_still=True)
        vl.material_override = None; sc.cycles.samples = keep[0]; sc.cycles.use_denoising = True
        sc.view_settings.view_transform = keep[1]; sc.view_settings.look = keep[2]
    json.dump(out, open(os.path.join(OUT, 'joints.json'), 'w'))
elif MODE == 'portrait':
    # long exposure: ghosts of earlier poses + the whole path of every fingertip, final pose sharp
    aim_cam(E('AZ', -5))
    for k in range(0, 29, 3):
        pose_all(k)
        FIG.hide_render = False; ENV.hide_render = False; OVL.hide_render = True
        sc.render.film_transparent = False; sc.cycles.samples = int(E('GSAMPLES', 40))
        sc.render.filepath = os.path.join(OUT, f'ghost_{k:02d}.png'); bpy.ops.render.render(write_still=True)
    for u in np.arange(0, 29.0001, 0.25): pose_all(u); overlay()
    render_pair('')
else:
    N = int(E('N', 60))
    for i in range(N):
        fr = i / (N - 1); pose_all(fr * 29); overlay(); aim_cam(-8 + 16 * fr); render_pair(f'_{i:03d}')
print('DONE')
