cd "$(dirname "$0")"
export MHASSETS="$(cygpath -w "$PWD/assets/mh")" SKIN='young_caucasian_male.mhmat' HAIR='short04.mhclo' CLOTH='male_casualsuit06.mhclo' KPOS=0.72 DIST=3.75 CZ=1.58 CX=0.09
N=60 SAMPLES=128 W=960 H=1080 "/c/Program Files/Blender Foundation/Blender 5.1/blender.exe" -b -P human.py -- seq asslema "$(cygpath -w "$PWD/final/human")" > final/human.log 2>&1
ls final/human/fig_*.png | wc -l
