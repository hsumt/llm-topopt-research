"""Run saved, ready AI formulations through the existing approval gate. Dry-run by default.
From repo root: python paired_runs.py audit_results.json [--approve NAME]
No model calls; no solver changes; never approves a mismatched or blocked configuration.
"""
import argparse, csv, json, math, os, sys, time, uuid
from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager

@contextmanager
def numerical_environment():
    # Do not expose model credentials to the numerical subprocess.
    keys=[k for k in os.environ if k.endswith('_API_KEY') or k in ('AZURE_OPENAI_KEY','AZURE_AI_KEY','AZURE_AI_FOUNDRY_KEY')]
    saved={k:os.environ.pop(k) for k in keys}
    try: yield
    finally: os.environ.update(saved)

def read(p): return json.loads(p.read_text())

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('audit',type=Path)
    ap.add_argument('--approve',help='Your name; explicit approval of printed matching saved plans')
    ap.add_argument('--manual-root',type=Path,default=Path('artifacts/tuesday'))
    ap.add_argument('--timeout',type=int,default=600)
    args=ap.parse_args()
    sys.path.insert(0,str(Path.cwd()))
    from project.ui import api,run_api
    from project import execution
    from project.solver.lbracket2d.config import case_config
    from project.experiments.numerical_queue import same_config
    from project.workflow import ready_to_try
    import numpy as np
    root=Path('artifacts/tuesday')/('paired_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:6])
    plans=[]
    for trial in read(args.audit)['trials']:
        fid,case=trial['fid'],trial['case']
        if trial['matrix_ready']!='True' or not trial['full_ready_recomputed'] or not trial['full_config_match']:
            print('SKIP audit-ineligible',trial['trial']); continue
        form=api.get(fid)
        if not form or not form.session or not ready_to_try(form.session) or form.state not in ('ready','approved'):
            print('SKIP current session not ready',fid); continue
        try: plan=run_api.plan_entry(fid,100,1)
        except (ValueError,RuntimeError) as exc:
            print('SKIP plan unavailable',fid,str(exc)); continue
        manual=args.manual_root/('manual_'+case)
        try:
            baseline=read(manual/'summary.json')
            if not (baseline['status']=='completed' and baseline['completed_iterations']==100 and baseline['mpi_ranks']==1 and same_config(baseline['input'],plan.solver_inputs) and same_config(case_config(case).to_dict(),plan.solver_inputs)):
                raise ValueError('manual/reference/config/budget mismatch')
        except (OSError,KeyError,ValueError) as exc:
            print('SKIP baseline',case,str(exc)); continue
        print('MATCH',trial['trial'],fid,'plan',plan.plan_hash)
        plans.append((trial,plan,manual,baseline))
    if not args.approve:
        print('DRY RUN ONLY:',len(plans),'eligible plans. Review above, then rerun with --approve YOUR_NAME.'); return
    root.mkdir(parents=True)
    rows=[]
    for trial,plan,manual,baseline in plans:
        fid=trial['fid']; row={'trial':trial['trial'],'case':trial['case'],'model':trial['model'],'fid':fid,'manual_dir':str(manual),'plan_hash':plan.plan_hash,'status':'not_started'}
        try:
            with numerical_environment():
                approval=run_api.approve([(fid,100,1,plan.plan_hash)],args.approve)
                run=run_api.launch(fid,approval)
            row['approval_id']=approval; row['run_id']=run
            # The execution service places the job inside a family directory.
            matches=list((execution.ARTIFACTS/'runs').glob('*/'+run))
            if len(matches)!=1: raise RuntimeError('Unable to identify unique run folder')
            rd=matches[0]; row['ai_dir']=str(rd/'solver')
            deadline=time.monotonic()+args.timeout
            while True:
                state=execution.run_status(rd)['state']
                if state not in ('starting','running'): break
                if time.monotonic()>deadline: raise TimeoutError('Run still active; inspect Jobs; no cancellation attempted')
                time.sleep(2)
            row['status']=state
            if state!='completed': raise RuntimeError('Numerical job ended '+state)
            ai=read(rd/'solver'/'summary.json')
            row['complete_config_match']=same_config(baseline['input'],ai['input'])
            row['same_budget']=ai['completed_iterations']==baseline['completed_iterations']==100 and ai['mpi_ranks']==baseline['mpi_ranks']==1
            row['same_dolfinx']=ai.get('dolfinx_version')==baseline.get('dolfinx_version')
            if not row['complete_config_match'] or not row['same_budget']: raise ValueError('Completed input or budget differs')
            for field in ('volume_fraction','compliance','stress_pnorm_pa'):
                a=baseline['last_evaluated_design'][field]; b=ai['last_evaluated_design'][field]
                row['manual_'+field]=a; row['ai_'+field]=b; row['delta_'+field]=b-a
                row['relative_delta_'+field]=abs(b-a)/max(abs(a),1e-30)
            a=np.load(manual/'states'/'density_final.npy',allow_pickle=False); b=np.load(rd/'solver'/'states'/'density_final.npy',allow_pickle=False)
            if a.shape!=b.shape: raise ValueError('density array shape differs')
            row['density_mae']=float(np.mean(np.abs(a-b))); row['density_max_abs']=float(np.max(np.abs(a-b)))
            row['status']='compared'
        except Exception as exc:
            row['error']=type(exc).__name__+': '+str(exc)
        rows.append(row)
        (root/'paired_results.json').write_text(json.dumps(rows,indent=2))
        with (root/'paired_results.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));writer.writeheader();writer.writerows(rows)
        print(row['trial'],row['status'],row.get('error',''),flush=True)
    print('Saved:',root)
if __name__=='__main__':main()
