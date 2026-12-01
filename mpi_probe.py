"""Fixed-budget MPI correctness and timing probe. Runs sequentially, no API calls.
From repository root: python mpi_probe.py --ranks 1 2 4 --iterations 30
"""
import argparse,csv,json,os,shutil,subprocess,sys,time,uuid
from datetime import datetime,timezone
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--ranks',type=int,nargs='+',default=[1,2]);p.add_argument('--iterations',type=int,default=30);p.add_argument('--repeats',type=int,default=1);p.add_argument('--timeout',type=int,default=180);a=p.parse_args()
    if min(a.ranks)<1 or a.iterations<1 or a.repeats<1: p.error('positive ranks/iterations/repeats required')
    if 1 not in a.ranks:p.error('include rank 1 as reference')
    ranks=sorted(set(a.ranks));root=Path('artifacts/tuesday')/('mpi_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:6]);root.mkdir(parents=True)
    env={k:v for k,v in os.environ.items() if not k.endswith('_API_KEY') and k not in ('AZURE_OPENAI_KEY','AZURE_AI_KEY','AZURE_AI_FOUNDRY_KEY')};env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    # Open MPI's root-run opt-in is required in this Docker environment. No oversubscription flag.
    if hasattr(os,'geteuid') and os.geteuid()==0:env.update(OMPI_ALLOW_RUN_AS_ROOT='1',OMPI_ALLOW_RUN_AS_ROOT_CONFIRM='1')
    rows=[];baseline=None;reference_runtime=[]
    for n in ranks:
        for rep in range(1,a.repeats+1):
            tag=f'r{n}_rep{rep}';out=root/tag;row={'ranks':n,'repeat':rep,'status':'not_started'}
            cmd=[sys.executable,'-u','-m','project.solver.lbracket2d.main','--case','cantilever2d','--output',str(out),'--max-iterations',str(a.iterations)]
            if n>1:
                if not shutil.which('mpiexec'):row['status']='mpi_unavailable';rows.append(row);continue
                cmd=['mpiexec','-n',str(n),*cmd]
            start=time.monotonic()
            try:
                with (root/(tag+'.log')).open('w') as f:
                    result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env,timeout=a.timeout)
                row['wall_s']=time.monotonic()-start;row['exit_code']=result.returncode
                if result.returncode:raise RuntimeError('nonzero exit; inspect log')
                s=json.loads((out/'summary.json').read_text());d=np.load(out/'states/density_final.npy',allow_pickle=False);h=np.loadtxt(out/'convergence.txt')
                if s['mpi_ranks']!=n or s['completed_iterations']!=a.iterations:raise RuntimeError('rank or iteration mismatch')
                row.update(solver_s=s['runtime_seconds'],**s['last_evaluated_design'])
                if n==1:reference_runtime.append(row['wall_s'])
                if baseline is None and n==1:baseline=(s,d,h)
                if baseline is not None:
                    bs,bd,bh=baseline;row['same_input']=s['input']==bs['input'];row['density_mae']=float(np.mean(np.abs(d-bd)));row['density_max_abs']=float(np.max(np.abs(d-bd)));row['history_max_abs_volume']=float(np.max(np.abs(np.atleast_2d(h)[:,1]-np.atleast_2d(bh)[:,1])))
                    row['relative_compliance_delta']=abs(row['compliance']-bs['last_evaluated_design']['compliance'])/max(abs(bs['last_evaluated_design']['compliance']),1e-30)
                    row['relative_stress_delta']=abs(row['stress_pnorm_pa']-bs['last_evaluated_design']['stress_pnorm_pa'])/max(abs(bs['last_evaluated_design']['stress_pnorm_pa']),1e-30)
                    row['raw_wall_speedup']=float(np.median(reference_runtime))/row['wall_s']
                row['status']='completed'
            except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired,KeyError) as e:row.update(status='failed',error=type(e).__name__+': '+str(e),wall_s=time.monotonic()-start)
            rows.append(row);print(tag,row,flush=True)
            (root/'mpi_results.json').write_text(json.dumps(rows,indent=2))
            with (root/'mpi_results.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
    print('Saved',root,'; do not interpret speedup until numerical agreement and repeated timings are established.')
if __name__=='__main__':main()
