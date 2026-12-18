cd "$(dirname "$0")"
export MHASSETS="$(cygpath -w "$PWD/assets/mh")" SKIN='young_caucasian_male.mhmat' HAIR='short04.mhclo' CLOTH='male_casualsuit06.mhclo' KPOS=0.72 DIST=3.75 CZ=1.58 CX=0.09
for s in cava hamdoullah; do
  rm -rf final/h_$s; mkdir -p final/h_$s
  N=30 SAMPLES=96 W=960 H=1080 "/c/Program Files/Blender Foundation/Blender 5.1/blender.exe" -b -P human.py -- seq $s "$(cygpath -w "$PWD/final/h_$s")" > final/h_$s.log 2>&1
  echo "$s $(ls final/h_$s/fig_*.png | wc -l)"
done
