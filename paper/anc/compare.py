"""Run both new calculations and check both mutations of each rule test."""
from pathlib import Path
import subprocess
import sys


def run(name):
    cmd=[sys.executable,'-I','-B',str(Path(__file__).with_name(name+'.py'))]
    job=subprocess.run(cmd,check=True,text=True,stdout=subprocess.PIPE)
    for d in (3,6):
        bad=subprocess.run(cmd+['--broken%d'%d],text=True,capture_output=True)
        assert bad.returncode and 'AssertionError' in bad.stderr,(name,d)
        print(name,'rejected broken',d)
    scores={}
    for line in job.stdout.splitlines():
        if line.startswith('case '):
            _,a,b,v=line.split()
            scores[float(a),float(b)]=float(v)
        else:
            print(line)
    return scores


a=run('incidence')
b=run('dual')
assert set(a)==set(b) and len(a)==66
gap=max(abs(a[k]-b[k]) for k in a)
assert gap<1e-7
print('PASS comparison',len(a),'cases; max difference',gap)
