"""Verify the copied analysis files and optionally the unchanged legacy sources.

Use --record-portability once during the migration to record only known path,
startup, documentation and test changes. Every other copied file must retain
its original SHA-256, including scientific helpers and frozen deliveries.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import time

ALLOWED = set('''LQG_MODELING_HANDOFF.md
collectCoPsSessionSummaries.m
exportCollectCoPsSessionSummariesForR.m
exportCoPsTwoTargetLqg.m
processCoPsEye.m
lqg-main/notebooks/exportCoPsSystemId.m
lqg-main/notebooks/exportKakiValueLearningHistories.m
lqg-main/notebooks/sessionio.py
lqg-main/notebooks/systemid_data.py
lqg-main/notebooks/test_cops_paths_notebooks.py
lqg-main/notebooks/test_sessionio_exports.py
lqg-main/notebooks/test_systemid_data.py
lqg-main/notebooks/systemId.ipynb
lqg-main/notebooks/TwoTargetIndependentFit.ipynb
lqg-main/notebooks/vl2_batch/README.txt
lqg-main/notebooks/vl2_batch/run.sh
r/.gitignore
r/all_sums.R
r/cops.Rproj
r/daily_new.R
r/day_summaries.R
r/day_sums.R
r/hmm_explore.R
r/may_sums.R
r/plot_nT_dens.R
r/sm_batch.R
r/sm_pars.R
r/sm_pupil.R
r/sm_selection.R
r/sm_tracking.R
r/functions/load_func.R
r/functions/readmat_func.R
r/functions/summary_func.R'''.splitlines())


def digest(path):
    if os.name == 'nt':
        path = Path('\\\\?\\' + str(path.resolve()))
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024**2), b''):
            result.update(chunk)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-sources', action='store_true')
    parser.add_argument('--record-portability', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    path = root/'migration/source-manifest.json'
    manifest = json.loads(path.read_text(encoding='utf-8'))
    overrides = {row['destination']: row['destination_sha256'] for row in manifest['modified_after_copy']}
    changed, failures = [], []
    copied_bytes = 0
    start = time.monotonic()
    for index, row in enumerate(manifest['files'], 1):
        relative = row['destination']
        actual = digest(root/relative)
        if args.record_portability:
            if actual != row['sha256']:
                if relative not in ALLOWED:
                    failures.append('Unexpected changed copy: '+relative)
                changed.append({'destination':relative, 'source_sha256':row['sha256'],
                                'destination_sha256':actual})
        elif actual != overrides.get(relative, row['sha256']):
            failures.append('Changed destination: '+relative)
        if args.verify_sources:
            source = Path(manifest['sources'][row['source_repo']]['path'])/row['source']
            if digest(source) != row['sha256']:
                failures.append('Changed legacy source: '+str(source))
        copied_bytes += row['bytes']
        if index % 500 == 0:
            print(f'Verified {index}/{len(manifest["files"])} copied files', flush=True)
    statuses = {}
    if args.verify_sources:
        for name, source in manifest['sources'].items():
            current = subprocess.check_output(['git','--no-optional-locks','-C',source['path'],
                'status','--porcelain=v1','--untracked-files=all'], text=True, encoding='utf-8')
            statuses[name] = current == source['status']
            if not statuses[name]:
                failures.append('Legacy git status changed: '+name)
    if args.record_portability and not failures:
        manifest['modified_after_copy'] = changed
        path.write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    report = dict(files_verified=len(manifest['files']), source_bytes=copied_bytes,
                  sources_verified=args.verify_sources, source_git_status_unchanged=statuses,
                  portability_changes=len(changed) if args.record_portability else len(overrides),
                  failures=failures, seconds=round(time.monotonic()-start,1))
    (root/'migration/verification-report.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
