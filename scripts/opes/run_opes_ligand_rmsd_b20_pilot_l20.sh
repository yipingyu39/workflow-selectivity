#!/usr/bin/env bash
# One isolated FFAR2-C2 OPES ligand-pose pilot at BARRIER=20 kJ mol^-1.
set -euo pipefail
: "${MD_DIR:?replica directory required}"
SOFT=/anew-vepfs/home/yipingyu/code/software/envs/GROMACS/soft
SCRIPTS=/anew-vepfs/home/yipingyu/code/project/selectivity/work/single_system_pilot/scripts
GMX="$SOFT/gromacs-2023.5-plumed/bin/gmx"
export PLUMED_ROOT="$SOFT/plumed-2.9.3/lib/plumed"
export PLUMED_KERNEL="$SOFT/plumed-2.9.3/lib/libplumedKernel.so"
export LD_LIBRARY_PATH="$SOFT/plumed-2.9.3/lib:$SOFT/plumed-2.9.3/lib/plumed:$SOFT/fftw-3.3.10/lib:$SOFT/gromacs-2023.5-plumed/lib:/anew-vepfs/home/yipingyu/code/software/HTMD/envs/htmd/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${OMP_THREADS:-20}"
cd "$MD_DIR"
test ! -e trajectory_complete.json
test ! -e production_20ns.log
nvidia-smi > gpu_inventory.txt
"$GMX" --version > engine_version.txt 2>&1
"$GMX" grompp -f mdp/production_20ns.mdp -c start.gro -r start.gro -p topology/topol.top -n structure/index.ndx -o production_20ns.tpr -po production_processed.mdp > grompp.log 2>&1
if grep -qiE '^WARNING|warning:' grompp.log; then tail -80 grompp.log; exit 2; fi
"$GMX" mdrun -deffnm production_20ns -ntmpi 1 -ntomp "$OMP_NUM_THREADS" -pin on -nb gpu -bonded cpu -pme cpu -plumed plumed.dat > production_mdrun.log 2>&1
python3 -I "$SCRIPTS/validate_parallel_production.py" "$MD_DIR"
