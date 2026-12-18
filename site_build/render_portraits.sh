cd "$(dirname "$0")"
export MHASSETS="$(cygpath -w "$PWD/assets/mh")" SKIN='young_caucasian_male.mhmat' HAIR='short04.mhclo' CLOTH='male_casualsuit06.mhclo' KPOS=0.72 TRAILN=200 SAMPLES=160 GSAMPLES=48 W=1200 H=1500
B="/c/Program Files/Blender Foundation/Blender 5.1/blender.exe"
run(){ rm -rf final/pp_$1; mkdir -p final/pp_$1; DIST=$2 CZ=$3 CX=$4 "$B" -b -P human.py -- portrait $1 "$(cygpath -w "$PWD/final/pp_$1")" > final/pp_$1.log 2>&1; python portrait_comp.py final/pp_$1 ../media/p_$1.webp; echo "$1 done"; }
run asslema 4.1 1.62 0.12
run cava 3.4 1.50 -0.05
run hamdoullah 3.4 1.55 0.05
