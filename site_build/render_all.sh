set -e
B="/c/Program Files/Blender Foundation/Blender 5.1/blender.exe"
cd "$(dirname "$0")"
for s in asslema cava hamdoullah; do f=1.0; [ $s = cava ] && f=0.75
  GLOW=0.08 CAMH=0.6 FIT=$f SAMPLES=256 W=1200 H=1500 "$B" -b -P scene.py -- portrait $s "$(cygpath -w "$PWD/final/p_$s.png")" > /dev/null 2>&1; echo "portrait $s"; done
GLOW=0.08 CAMH=0.6 FIT=1.0 SAMPLES=192 W=1200 H=630 "$B" -b -P scene.py -- still asslema "$(cygpath -w "$PWD/final/og.png")" 0.8 > /dev/null 2>&1; echo og
N=60 GLOW=0.08 CAMH=0.6 FIT=1.0 SAMPLES=128 W=960 H=1080 "$B" -b -P scene.py -- seq asslema "$(cygpath -w "$PWD/final/hero")" > /dev/null 2>&1; echo hero
echo ALLDONE
