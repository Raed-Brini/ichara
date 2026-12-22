"""Run before every publish: adds a fingerprint to each style and script link in docs/index.html,
so a returning visitor's browser never mixes an old saved file with the new page."""
import re, hashlib, os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'docs')
p = os.path.join(D, 'index.html'); s = open(p, encoding='utf-8').read()
def f(m):
    b = open(os.path.join(D, m[2]), 'rb').read().replace(b'\r\n', b'\n')
    return f'{m[1]}"{m[2]}?v={hashlib.md5(b).hexdigest()[:8]}"'
s, n = re.subn(r'((?:href|src)=)"([\w-]+\.(?:css|js))(?:\?v=\w+)?"', f, s)
open(p, 'w', encoding='utf-8').write(s); print(n, 'links stamped')
