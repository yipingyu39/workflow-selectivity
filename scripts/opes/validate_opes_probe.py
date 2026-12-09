#!/usr/bin/env python3
"""Validate actual engine/PLUMED evidence, not redirected stdout alone."""
import argparse,json,math,re
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--recovered-report',action='store_true');a=p.parse_args();root=a.directory
engine=(root/'capability.log').read_text();stdout=(root/'mdrun.log').read_text()
rows=[list(map(float,l.split())) for l in (root/'COLVAR').read_text().splitlines() if l and not l.startswith('#')]
assert len(rows)>=31 and all(math.isfinite(v) for row in rows for v in row)
assert 'Action OPES_METAD' in engine and 'Finished mdrun' in engine
assert 'short-ranged interactions on the GPU' in stdout
assert (root/'KERNELS').stat().st_size>0 and (root/'STATE').stat().st_size>0
assert (root/'capability.gro').exists()
steps=re.findall(r'Step\s+Time\s*\n\s*(\d+)\s+([0-9.eE+-]+)',engine);assert steps and int(steps[-1][0])>=30
report={'scope':'toolchain capability only; pmx demo atom groups, not FFAR production','queue':'L20','split_group_rmsd_and_opes_gpu_md_passed':True,'colvar_rows':len(rows),'last_step':int(steps[-1][0]),'last_time_ps':float(steps[-1][1]),'report_check_recovered':a.recovered_report,'cloud_task_status':'Failed due to original report checker reading wrong log' if a.recovered_report else 'see task status','ffar_cmd_replicas_completed':0,'pmx_scientific_cycle_validated':False}
(root/'probe_report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
