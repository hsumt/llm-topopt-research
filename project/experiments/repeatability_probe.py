"""Repeat each saved manual/AI solver input in fresh single-rank processes.
No model calls, approval changes, retries, or production source edits.
Run from repo root: python -m project.experiments.repeatability_probe PAIRED_JSON.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
from project.storage import canonical
from project.experiments.metrics import density_errors, relative_difference

FIELDS = ('volume_fraction', 'compliance', 'stress_pnorm_pa')


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def compare(summary, density, ref, ref_density, prefix):
    mae, maximum = density_errors(ref_density, density)
    result = {prefix + '_density_mae': mae,
              prefix + '_density_max_abs': maximum}
    for key in FIELDS:
        a, b = summary['last_evaluated_design'][key], ref['last_evaluated_design'][key]
        result[prefix + '_relative_' + key] = relative_difference(b, a)
    return result


def load_run(path):
    summary = read(path / 'summary.json')
    if (summary['status'] != 'completed' or summary['mpi_ranks'] != 1
            or summary['completed_iterations'] != 100):
        raise ValueError(f'Expected completed single-rank 100-iteration run: {path}')
    density = np.load(path / 'states/density_final.npy', allow_pickle=False)
    if not np.isfinite(density).all() or not all(np.isfinite(summary['last_evaluated_design'][k]) for k in FIELDS):
        raise ValueError(f'Non-finite results: {path}')
    return summary, density


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paired', type=Path)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--timeout', type=int, default=300)
    args = parser.parse_args()
    if args.repeats < 1 or args.timeout < 1:
        parser.error('Positive repeats and timeout required')
    pairs = read(args.paired)
    if not pairs or any(p['status'] != 'compared' or not p['complete_config_match'] or not p['same_budget'] for p in pairs):
        parser.error('Expected completed matched pairs')
    refs = []
    for p in pairs:
        manual, md = load_run(Path(p['manual_dir']))
        ai, ad = load_run(Path(p['ai_dir']))
        refs.append((p['case'], manual, md, ai, ad))
    root = Path('artifacts/tuesday') / ('repeatability_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:6])
    root.mkdir(parents=True)
    # Preserve actual inputs separately; do not round or modify numeric values.
    metadata = []
    for case, manual, md, ai, ad in refs:
        for group, s in [('manual', manual), ('ai', ai)]:
            write(root / f'{case}_{group}_input.json', s['input'])
        metadata.append({'case': case, 'exact_serialized_input_match': canonical(manual['input']) == canonical(ai['input']),
                         'input_differences': {k: [manual['input'].get(k), ai['input'].get(k)] for k in sorted(manual['input'].keys() | ai['input'].keys()) if k not in manual['input'] or k not in ai['input'] or canonical(manual['input'][k]) != canonical(ai['input'][k])}})
    write(root / 'provenance.json', {'paired_sha256': hashlib.sha256(args.paired.read_bytes()).hexdigest(), 'repeats_per_input': args.repeats, 'timeout_seconds': args.timeout, 'git_head': subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(), 'source_sha256': {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path('project/solver').rglob('*.py'))}, 'inputs': metadata})
    env = {k:v for k,v in os.environ.items() if not any(s in k.upper() for s in ('API_KEY','TOKEN','SECRET','PASSWORD')) and not k.startswith(('AZURE_','ANTHROPIC_','OPENAI_','FORMULATION_'))}
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    rows = []
    print('Output:', root, flush=True)
    print('Planned fresh runs:', len(refs)*2*args.repeats, flush=True)
    for case, manual, md, ai, ad in refs:
        # Alternate inputs to reduce systematic order effects. Retain all failures.
        for repeat in range(1, args.repeats+1):
            for group, target in [('manual',manual),('ai',ai)]:
                if shutil.disk_usage(root).free < 1024**3:
                    raise SystemExit('Less than 1 GiB free; stopping before next attempt. Prior evidence retained.')
                tag = f'{case}_{group}_r{repeat}'
                out = root / tag
                row = {'case':case, 'input_group':group, 'repeat':repeat, 'status':'failed'}
                start = time.monotonic()
                try:
                    with (root / (tag+'.log')).open('w') as log:
                        proc = subprocess.run([sys.executable,'-u','-m','project.solver.structural2d.main','--config',str(root / f'{case}_{group}_input.json'),'--output',str(out),'--max-iterations','100'], env=env, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
                    row['exit_code'] = proc.returncode
                    if proc.returncode:
                        raise RuntimeError('Nonzero solver exit; see log')
                    summary, density = load_run(out)
                    if canonical(summary['input']) != canonical(target['input']):
                        raise ValueError('Exact saved input differs after replay')
                    if summary['dolfinx_version'] != target['dolfinx_version']:
                        raise ValueError('DOLFINx version differs from original')
                    row.update({k: summary['last_evaluated_design'][k] for k in FIELDS})
                    row.update(compare(summary,density,manual,md,'vs_manual_original'))
                    row.update(compare(summary,density,ai,ad,'vs_ai_original'))
                    row['status']='compared'
                except (OSError, ValueError, KeyError, RuntimeError, subprocess.TimeoutExpired) as exc:
                    row['error']=f'{type(exc).__name__}: {exc}'
                row['wall_s']=time.monotonic()-start
                rows.append(row)
                write(root/'repeatability.json', rows)
                with (root/'repeatability.csv').open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
                    writer.writeheader(); writer.writerows(rows)
                print(tag, row['status'], row.get('error',''), flush=True)
    print('Finished:', root, flush=True)
    return int(any(r['status'] != 'compared' for r in rows))


if __name__ == '__main__':
    raise SystemExit(main())
