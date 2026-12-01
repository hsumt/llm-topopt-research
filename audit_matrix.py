"""Read-only, no-API audit of saved first-pass ATO matrix trials.
Run from repository root: python /path/audit_matrix.py matrix.csv > audit.json
Requires current repository imports. Does not approve or run any solver.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))


def audit(row, root):
    from project.models import Session
    from project.lbracket import assess_spec, CODE_KEY_PREFIX
    from project.spec_normalization import source_alignment_issues
    from project.workflow import ready_to_try
    from project.solver.lbracket2d.config import case_config
    from project.experiments.numerical_queue import same_config
    fid = row['FID']
    if not fid or any(c not in '0123456789abcdefABCDEF' for c in fid):
        raise ValueError('Invalid formulation ID')
    path = root / fid / 'session.json'
    session = Session.model_validate_json(path.read_text())
    parsed = bool(session.parse_completed)
    assessment = assess_spec(session.spec) if parsed else None
    source = source_alignment_issues(session.spec, session.original_request) if parsed else []
    code_issues = [i.model_dump(mode='json') for i in assessment.issues if i.blocking] if assessment else []
    review_issues = [i.model_dump(mode='json') for i in session.review.issues if i.blocking]
    # Counterfactual without LLM review; never a production execution authorization.
    code_ready = bool(parsed and assessment and assessment.ready and not source)
    actual = assessment.config.to_dict() if assessment and assessment.config else None
    reference = case_config(row['Case']).to_dict() if row['Case'] not in {'missing_force','unsupported_3d'} else None
    differences = None
    if actual is not None and reference is not None:
        differences = {k: {'actual': actual.get(k), 'reference': reference.get(k)}
                       for k in sorted(actual.keys() | reference.keys())
                       if k not in actual or k not in reference or not same_config(actual[k], reference[k])}
    return {'trial':row['Trial'], 'model':row['Model'], 'case':row['Case'], 'fid':fid,
            'parsed':parsed, 'matrix_ready':row['Ready'], 'matrix_fidelity':row['Fidelity'],
            'parser_plus_code_ready_counterfactual':code_ready,
            'full_ready_recomputed':ready_to_try(session),
            'full_config_match':same_config(actual, reference) if actual is not None and reference is not None else None,
            'full_config_differences':differences,
            'code_blockers':code_issues, 'source_alignment_issues':[i.model_dump(mode='json') for i in source],
            'merged_review_blockers':review_issues,
            'non_code_review_blockers':[i for i in review_issues if not i['key'].startswith(CODE_KEY_PREFIX)],
            'questions':[q.model_dump(mode='json') for q in session.review.questions],
            'failure':session.failure.model_dump(mode='json') if session.failure else None,
            'revision_count':len(session.revisions),
            'usage':[u.model_dump(mode='json') for u in session.usage]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv', type=Path)
    p.add_argument('--formulations',type=Path,default=Path('artifacts/formulations'))
    args=p.parse_args()
    results=[]
    with args.csv.open(newline='') as f:
        for row in csv.DictReader(f):
            try:
                results.append(audit(row,args.formulations))
            except Exception as exc:
                results.append({'trial':row.get('Trial'),'error':type(exc).__name__+': '+str(exc)})
    print(json.dumps({'note':'Retrospective first-pass readiness counterfactual, not a live parser-only experiment. Current code may differ from the code that generated the trial. No run approvals.', 'trials':results},indent=2))
    return int(any('error' in r for r in results))

if __name__=='__main__':
    raise SystemExit(main())
