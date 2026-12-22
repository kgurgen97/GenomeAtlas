"""Run from frozen inputs in a separate directory. No network calls."""
from pathlib import Path
import os
import argparse
import shutil
import subprocess
import sys
for key in ['OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
import pandas as pd
import numpy as np

root=Path(__file__).resolve().parent
tasks={'ecology': ('.', 'reproduce_ecological_bias reproduce_diet reproduce_baselines'),
       'selection': ('analysis','selection holdout frontier ml strict rerun_ml'),
       'phylogeny': ('link','joint'),
       'forecast': ('kit','forecast_test'),
       'assemblies': ('.','quality/check quality/audit')}
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('task',choices=[*tasks,'all'],default='all',nargs='?')
task=parser.parse_args().task

def compare(actual,reference):
    pd.testing.assert_frame_equal(pd.read_csv(actual),pd.read_csv(reference),rtol=1e-8,atol=1e-9)
    print('Verified',reference.name,flush=True)

for name,(folder,scripts) in tasks.items():
    if task not in (name,'all'):
        continue
    run=root/'runs'/name
    run.mkdir(exist_ok=True,parents=True)
    for f in (root/folder).glob('*.py'):
        shutil.copy2(f,run/f.name)
    if folder=='.':
        for f in root.glob('Data_S*.csv'):
            if name=='assemblies' and f.stem not in ('Data_S12','Data_S26'):
                continue
            shutil.copy2(f,run/f.name)
    data=root/'analysis/data'
    if name=='assemblies':
        shutil.copytree(root/'quality',run/'quality',dirs_exist_ok=True)
        shutil.copytree(data,run/'sixnew/data',dirs_exist_ok=True)
    elif name=='selection':
        shutil.copytree(data,run/'data',dirs_exist_ok=True)
    elif name in ('forecast','phylogeny'):
        shutil.copytree(data,run,dirs_exist_ok=True)
    for script in scripts.split():
        print('Running',script,flush=True)
        subprocess.run([sys.executable,script+'.py'],cwd=run,check=True)
    if name=='selection':
        for i,file in [(3,'strategies'),(4,'holdout'),(7,'frontier'),(8,'strict_frontier'),(9,'costs'),(10,'repeated')]:
            compare(run/'results'/(file+'.csv'),root/f'Data_S{i}.csv')
    if name=='phylogeny':
        compare(run/'joint.csv',root/'analysis/expected_joint.csv')
    if name=='ecology':
        compare(run/'baseline_results.csv',root/'Data_S34.csv')
        np.testing.assert_allclose(pd.read_csv(run/'ecological_bias.csv').estimate,[6.627375,5.906214,89.118449],atol=1e-6)
    if name=='assemblies':
        for i in (27,28,29,32):
            compare(run/f'Data_S{i}.csv',root/f'Data_S{i}.csv')
        compare(run/'quality/tail.csv',root/'Data_S30.csv')
        compare(run/'quality/distances.csv',root/'Data_S31.csv')
    if name=='forecast':
        compare(run/'performance.csv',root/'analysis/expected_forecast.csv')
