import re, shutil, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
SRC = '../index.html'
if not os.path.exists('index.prev.html'):
    shutil.copy(SRC, 'index.prev.html')
s = open('index.prev.html', encoding='utf-8').read()
R = lambda n: open(n, encoding='utf-8').read()

def rep(a, b, count=1):
    global s
    assert s.count(a) == count, (s.count(a), a[:80])
    s = s.replace(a, b)

# ---- head
rep('Dusk-coast landing page in warm sand and orange with an animated skeleton-and-particle signer waving hello, in English, French and Arabic.',
    'Dusk-coast landing page in warm sand and orange. Its hero plays a Blender render of a real recorded sign; it has an interactive 3D viewer of real landmark data, long-exposure sign portraits, a research section (model card, data card, limits, citation) and a founder section for Raed Brini. English, French and Arabic.')
rep('<meta property="og:title" content="Ichara: Tunisian Sign Language">', '<meta property="og:title" content="Ichara: Tunisian Sign Language, by Raed Brini">')
rep('</style>', R('new.css') + '</style>')

# ---- nav
rep('<a href="#idea" data-t="n1">The idea</a><a href="#how" data-t="n2">How it works</a><a href="#database" data-t="n3">The database</a><a href="#community" data-t="n4">Community</a>',
    '<a href="#idea" data-t="n1">The idea</a><a href="#anatomy" data-t="n2b">Anatomy</a><a href="#database" data-t="n3">The database</a><a href="#research" data-t="n5">Research</a><a href="#community" data-t="n4">Community</a>')
rep('@media(max-width:960px){.links{display:none}', '@media(max-width:1120px){.links{display:none}')

# ---- hero panel: Blender sequence replaces the drawn figure
rep('<div class="panel" aria-label="Illustration: a signer drawn as tracking points waves the greeting Asslema, and the system recognises it">',
    '<div class="panel" role="img" aria-label="Blender render of a realistic 3D person signing the greeting Asslema, moving exactly as in a real 30-frame recording, with the tracked points drawn over the hand and face; the system recognises it" data-ta="pn_aria">')
rep('<div class="ph"><span class="live" data-t="pn_live">Live · reading 30 frames</span>',
    '<div class="ph"><span class="live"><span data-t="pn_live">Real recording · frame</span> <span class="fn"><b id="fn">01</b>/30</span></span>')
rep('<canvas id="fig" aria-hidden="true"></canvas>', '<canvas id="seq" aria-hidden="true"></canvas>')
rep('<small data-t="pn_note">Only these points are kept, never the video.</small>',
    '<small data-t="pn_note">A 3D human in Blender, posed bone by bone from a real recording: every finger follows the tracked points. Only points are kept, never video.</small>')
rep('#fig{width:100%;height:100%;display:block}', '')

# ---- new sections, in reading order
rep('<section class="band" id="how" style="padding-top:0">', R('frag_sections.html') + '\n<section class="band" id="how">')
rep('<section class="band" id="results">', R('frag_later.html') + '\n<section class="band" id="results" style="padding-top:0">')
rep('<section class="band" id="community" style="padding-top:0">', R('frag_research.html') + '\n<section class="band" id="community">')
rep('<section class="band join" id="join" style="padding-top:0">', R('frag_founder.html') + '\n<section class="band join" id="join">')

# ---- results: no big score
rep('<div class="score">19/19<small data-t="r_bc">held-back test clips recognised</small></div>', '')
# ---- footer credit
rep('<span data-t="ft2">Built with MediaPipe, PyTorch and Python</span>',
    '<span data-t="ft2">Built with MediaPipe, PyTorch and Python</span><span data-t="ft4">3D human: MakeHuman CC0 assets, rendered in Blender</span>')
rep('<span data-t="ft1">An open project for Tunisian Sign Language</span>',
    '<span><span data-t="ft1">An open project for Tunisian Sign Language</span> · © 2026 Raed Brini</span>')

# ---- script: drop the old drawn figure, add data + translations + new players
a = s.index('/* ---------- signer: skeleton + particles ---------- */')
b = s.index('}\n</script>', a)
s = s[:a] + s[b:]
rep('const EN={', R('i18n_new.js') + '\nconst EN={')
# attribute translations (aria-label / alt)
rep("els.forEach(e=>{if(!(e.dataset.t in EN))EN[e.dataset.t]=e.innerHTML});",
    "els.forEach(e=>{if(!(e.dataset.t in EN))EN[e.dataset.t]=e.innerHTML});\n"
    "const tas=[...document.querySelectorAll('[data-ta]')],TA=e=>e.tagName==='IMG'?'alt':'aria-label';\n"
    "tas.forEach(e=>{EN[e.dataset.ta]=e.getAttribute(TA(e))});EN.a_play='Play';EN.a_pause='Pause';")
rep("  els.forEach(e=>{e.innerHTML=T(e.dataset.t)});",
    "  els.forEach(e=>{e.innerHTML=T(e.dataset.t)});\n  tas.forEach(e=>e.setAttribute(TA(e),T(e.dataset.ta)));\n  const pb=document.getElementById('vplay');if(pb)pb.setAttribute('aria-label',T(pb.querySelector('path').getAttribute('d').includes('l10')?'a_play':'a_pause'));")
rep("const msg=document.getElementById('msg');", "window.ichT=k=>T(k);\nconst msg=document.getElementById('msg');")
rep('pn_aria', 'pn_aria')  # sanity
s = s.replace('<script>\n{', '<script type="application/json" id="signs">' + R('signs.min.json') + '</script>\n<script>\n{', 1)
s = s.replace('}\n</script>\n</body>', '}\n' + R('new.js') + '</script>\n</body>', 1)
D_AR_EXTRA = "Object.assign(D.fr,{pn_aria:\"Rendu Blender d’une personne qui signe la salutation Asslema, en bougeant exactement comme dans un vrai enregistrement de 30 images, avec les points suivis dessinés sur la main et le visage ; le système la reconnaît\"});Object.assign(D.ar,{pn_aria:\"تصيير في Blender لشخص يؤدّي تحيّة عسلامة، يتحرّك تمامًا كما في تسجيل حقيقي من 30 صورة، مع النقاط المتتبَّعة على اليد والوجه، ويتعرّف عليها النظام\"});\n"
rep('\nconst EN={', '\n' + D_AR_EXTRA + 'const EN={')

# ---- sign-up form: outside Claude, open the visitor's email app instead
rep("  if(!db||!uid){say('msg_off');return}",
    "  if(!db||!uid){const body=[T('f_name')+': '+name,T('f_email')+': '+email,T('f_role')+': '+(document.querySelector('#f-role option:checked')||{}).textContent,T('f_city')+': '+v('f-city'),'',v('f-msg')].join('\\n');"
    "location.href='mailto:commandantbrini@gmail.com?subject='+encodeURIComponent('Ichara: '+T('mail_subj')+' - '+name)+'&body='+encodeURIComponent(body);say('msg_mail');return}")
rep("const EN={msg_ok:", "const EN={mail_subj:'new contributor',msg_mail:'Your email app is opening with your details. Just press send.',msg_ok:")
rep("Object.assign(D.fr,{h_b2:", "Object.assign(D.fr,{mail_subj:'nouveau contributeur',msg_mail:'Votre messagerie s’ouvre avec vos informations. Il ne reste qu’à envoyer.',h_b2:")
rep("Object.assign(D.ar,{h_b2:", "Object.assign(D.ar,{mail_subj:'مساهم جديد',msg_mail:'يُفتح بريدك الإلكتروني مع بياناتك. ما عليك إلّا الضغط على إرسال.',h_b2:")
open(SRC, 'w', encoding='utf-8').write(s)
print('written', len(s))
