"""First-pass V3 prompt evaluation, using the production formulation API.
Run from repo root: python -m project.experiments.evaluate_formulations PACKET. Dry-run by default; --live sends paid model requests.
No clarification, approval, solver execution, or changes to production code.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone
from uuid import uuid4
from zipfile import ZipFile

REFERENCE = {
    'C01': 'cantilever2d', 'C02': 'cantilever2d_partial',
    'C03': 'cantilever2d_axial', 'C04': 'cantilever2d_bottom_patch',
    'C05': 'cantilever2d_roller', 'M01': 'half_mbb2d_patch',
    'M02': 'half_mbb2d_shifted_patch', 'L01': 'simplified_2D_holes',
    'L02': 'lbracket2d_partial', 'L03': 'lbracket2d_two_segments',
}
CASES = tuple(REFERENCE) + ('Q01', 'Q02', 'Q03', 'N01', 'N02', 'N03', 'N04', 'X01')


def read_prompts(path):
    with ZipFile(path) as archive:
        found = {}
        for entry in archive.namelist():
            p = Path(entry)
            if p.parent.name != 'prompts' or p.suffix != '.txt' or p.stem not in CASES:
                continue
            if p.stem in found:
                raise ValueError(f'Duplicate prompt: {p.stem}')
            raw = archive.read(entry).decode('utf-8')
            brief, sep, context = raw.partition('Additional context:')
            found[p.stem] = (brief.strip(), context.strip() if sep else None,
                             hashlib.sha256(raw.encode('utf-8')).hexdigest())
    if set(found) != set(CASES):
        raise ValueError(f'Missing prompts: {sorted(set(CASES) - set(found))}')
    return found


def fingerprint(root):
    paths = sorted(p for p in (root / 'project').rglob('*.py')
                   if '__pycache__' not in p.parts and p.is_file())
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths}


def expected_state(prompt_id):
    if prompt_id in REFERENCE:
        return 'ready'
    if prompt_id.startswith('Q'):
        return 'needs_input'
    if prompt_id == 'N01':
        return 'blocked'  # physical invalidity, not necessarily capability rejection
    if prompt_id.startswith('N'):
        return 'unsupported'
    return 'exploratory'


def measure(prompt_id, form):
    from project.experiments.benchmark import FIELDS, same, session_metrics
    from project.experiments.metrics import same_config, configuration_differences
    from project.formulation.validation import assess_spec
    from project.formulation.models import CODE_KEY_PREFIX
    from project.solver.structural2d.config import case_config
    from project.formulation.normalization import source_alignment_issues

    expected = expected_state(prompt_id)
    session = form.session
    record = dict(prompt_id=prompt_id, case=REFERENCE.get(prompt_id, prompt_id),
                  fid=form.fid, expected_state=expected, actual_state=form.state,
                  parsed=False, failure=form.error or None, matrix_ready='False',
                  full_ready_recomputed=False, full_config_match=None,
                  critical_field_match=None, full_config_differences=None,
                  critical_field_mismatches=None, code_only_ready=False,
                  code_blockers=[], source_alignment_issues=[], reviewer_blockers=[],
                  questions=[], model_calls=0, input_tokens=0, output_tokens=0,
                  cache_hits=0, revision_count=0, blocked_without_model_failure=False,
                  state_match=None, engineering_review='pending')
    if session is None:
        return record
    metrics = session_metrics(session, form.error)
    ready = metrics.pop('ready')
    record.update(metrics, revision_count=len(session.revisions))
    record['usage'] = [u.model_dump(mode='json') for u in session.usage]
    record['questions'] = [q.model_dump(mode='json') for q in session.review.questions]
    record['reviewer_blockers'] = [i.model_dump(mode='json') for i in session.review.issues
                                   if i.blocking and not i.key.startswith(CODE_KEY_PREFIX)]
    if not session.parse_completed:
        return record
    assessment = assess_spec(session.spec)
    alignment = source_alignment_issues(session.spec, session.original_request)
    record['code_blockers'] = [i.model_dump(mode='json') for i in assessment.issues if i.blocking]
    record['source_alignment_issues'] = [i.model_dump(mode='json') for i in alignment]
    record['code_only_ready'] = bool(assessment.ready and not alignment)
    record['full_ready_recomputed'] = ready
    record['matrix_ready'] = str(ready)
    actual = assessment.config
    record['solver_config'] = actual.to_dict() if actual else None
    if prompt_id in REFERENCE and actual is not None:
        ref = case_config(REFERENCE[prompt_id])
        a, b = actual.to_dict(), ref.to_dict()
        record['full_config_match'] = same_config(a, b)
        record['full_config_differences'] = configuration_differences(a, b)
        mismatches = [f for f in FIELDS if not same(getattr(actual, f), getattr(ref, f))]
        record['critical_field_mismatches'] = mismatches
        record['critical_field_match'] = not mismatches
    if not record['failure'] and form.state != 'failed':
        blocked = not ready and form.state in ('needs_input', 'unsupported')
        record['blocked_without_model_failure'] = blocked
        if expected != 'exploratory':
            record['state_match'] = blocked if expected == 'blocked' else form.state == expected
    return record


def save_results(root, rows):
    # The paired_runs module can consume trials with the same readiness and exact-config keys.
    (root / 'evaluation.json').write_text(json.dumps({'trials': rows}, indent=2), encoding='utf-8')
    fields = ['trial', 'prompt_id', 'case', 'model', 'fid', 'expected_state', 'actual_state',
              'parsed', 'failure', 'matrix_ready', 'full_ready_recomputed', 'code_only_ready',
              'critical_field_match', 'full_config_match', 'state_match', 'blocked_without_model_failure',
              'question_count', 'code_blocker_count', 'reviewer_blocker_count', 'source_alignment_count',
              'model_calls', 'input_tokens', 'output_tokens', 'cache_hits', 'latency_s', 'engineering_review']
    with (root / 'evaluation.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, 'question_count': len(row.get('questions', [])),
                'code_blocker_count': len(row.get('code_blockers', [])),
                'reviewer_blocker_count': len(row.get('reviewer_blockers', [])),
                'source_alignment_count': len(row.get('source_alignment_issues', []))})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('packet', type=Path, help='Alex_ATO_Benchmarks_v3.zip')
    p.add_argument('--cases', nargs='+', choices=CASES, default=list(CASES))
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--live', action='store_true', help='Explicitly authorize paid model calls')
    p.add_argument('--model', help='Override configured deployment before importing project.agents.client')
    p.add_argument('--provider', choices=['azure', 'anthropic'])
    p.add_argument('--timeout', type=float, default=240.)
    args = p.parse_args()
    if args.repeats < 1 or args.timeout <= 0:
        p.error('positive repeats and timeout required')
    repo = Path.cwd().resolve()
    if not (repo / 'project' / 'app.py').is_file():
        p.error('run from the repository root')
    prompts = read_prompts(args.packet)
    selected = list(dict.fromkeys(args.cases))
    for name in selected:
        print(name, expected_state(name), REFERENCE.get(name, ''), prompts[name][2][:12])
    print(f'{len(selected) * args.repeats} first-pass trials; normally parse + reviewer calls per trial.')
    if not args.live:
        print('DRY RUN: no API calls. Add --live to run the evaluation.')
        return 0
    if args.model:
        os.environ['FORMULATION_MODEL'] = args.model
    if args.provider:
        os.environ['FORMULATION_PROVIDER'] = args.provider
    from project.agents import client as ai
    from project.services import formulations as api
    print(f'Model: {ai.MODEL}; provider: {ai.PROVIDER}; transport: {ai._transport()}', flush=True)
    if not ai.MODEL:
        p.error('No configured model deployment')
    root = repo / 'artifacts' / 'tuesday' / 'evaluation' / ('v3_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:6])
    root.mkdir(parents=True)
    print('Output:', root, flush=True)
    before = fingerprint(repo)
    provenance = {'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  'git_status': subprocess.check_output(['git', 'status', '--short'], text=True),
                  'source_sha256': before, 'packet_sha256': hashlib.sha256(args.packet.read_bytes()).hexdigest(),
                  'model': ai.MODEL, 'provider': ai.PROVIDER, 'transport': ai._transport(),
                  'prompt_ids': selected, 'repeats': args.repeats,
                  'note': 'First-pass readiness is not engineering correctness. No approvals or solves. Manual review pending.'}
    (root / 'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    rows = []
    for name in selected:
        for repeat in range(1, args.repeats + 1):
            trial = f'{name}_r{repeat}'
            folder = root / trial
            folder.mkdir()
            brief, context, prompt_hash = prompts[name]
            ai.CACHE_DIR = folder / 'empty_cache'
            started = time.monotonic()
            fid = None
            try:
                fid = api.start_formulation(brief, context)
                (folder / 'fid.txt').write_text(fid + '\n', encoding='utf-8')
                while True:
                    form = api.get(fid)
                    if form and form.state != 'working':
                        break
                    if time.monotonic() - started > args.timeout:
                        raise TimeoutError('Formulation still active')
                    time.sleep(.25)
                if form.session is not None:
                    (folder / 'session.json').write_text(form.session.model_dump_json(indent=2), encoding='utf-8')
                row = measure(name, form)
            except Exception as error:
                row = {'prompt_id': name, 'case': REFERENCE.get(name, name), 'fid': fid,
                       'expected_state': expected_state(name), 'actual_state': 'runner_error',
                       'failure': type(error).__name__, 'matrix_ready': 'False',
                       'full_ready_recomputed': False, 'full_config_match': None}
            row.update(trial=trial, model=ai.MODEL, provider=ai.PROVIDER, prompt_sha256=prompt_hash,
                       latency_s=round(time.monotonic() - started, 3))
            rows.append(row)
            save_results(root, rows)
            print(trial, row['actual_state'], 'config_match=', row.get('full_config_match'),
                  'state_match=', row.get('state_match'), 'failure=', row.get('failure'), flush=True)
            if row['actual_state'] == 'runner_error':
                print('Stopped after runner error; partial evidence saved. Inspect the saved formulation before restarting.')
                return 1
            if fingerprint(repo) != before:
                print('Production source changed during trial; stopping. Do not combine this batch with a fixed-source baseline.')
                return 1
    print('Complete. Review evaluation.csv and evaluation.json; no solves launched.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
