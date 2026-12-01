"""Generate a one-page display timing report for human recordings."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import pandas as pd

from .frame_report_diode import decode_trial_record
from .frame_report_pdf import write_frame_report
from .frame_report_vbl import extract_vbl, scored_main_trials, summarize_vbl_trials
from .report_pipeline import (
    ROOT, _load_ex, _participant_key, _project_root, _recording_layout, sha256,
)


@dataclass(frozen=True)
class Recording:
    subject: str
    label: str
    path: Path


def _items(value):
    if value is None:
        return []
    if isinstance(value, (str, os.PathLike)):
        return [value]
    return list(value)


def _subject_sources(subject, data):
    subject_key = _participant_key(subject)
    folders = [folder for folder in data.iterdir()
               if folder.is_dir() and re.fullmatch(r"[A-Za-z0-9_-]+", folder.name)
               and _participant_key(folder.name) == subject_key]
    if len(folders) != 1:
        raise ValueError(f"Expected one subject folder for {subject!r} under {data}")
    folder = folders[0]
    layouts = {path: _recording_layout(path, folder) for path in sorted(folder.rglob("*.mat"))}
    experimental_scopes = {scope for scope, role in layouts.values() if role == "experimental"}
    return [
        (path.resolve(), folder.name, False)
        for path, (scope, role) in layouts.items()
        if role == "experimental" or (role == "legacy" and scope not in experimental_scopes)
    ]


def _explicit_source(item):
    path = Path(item).expanduser().resolve()
    if not path.is_file() or path.suffix.casefold() != ".mat":
        raise ValueError(f"Expected a session MAT file: {path}")
    named_subject = re.match(r"([A-Za-z]+\d+)[_.-]", path.name)
    subject = named_subject[1] if named_subject else path.stem
    if named_subject:
        key = _participant_key(subject)
        subject = next((parent.name for parent in path.parents
                        if re.fullmatch(r"[A-Za-z]+\d+", parent.name)
                        and _participant_key(parent.name) == key), subject)
    return path, subject, True


def _recording_labels(sources):
    subjects = Counter(subject for _, subject, _ in sources)
    seen = Counter()
    for number, (path, subject, _) in enumerate(sources, 1):
        seen[subject] += 1
        label = subject if len(subject) <= 12 else f"Run {number}"
        if subjects[subject] > 1:
            label = f"{label} / {seen[subject]}"
        yield Recording(subject, label, path)


def _sources(subjects, project_root, session_files):
    selected_subjects = _items(subjects)
    sources = [_explicit_source(path) for path in _items(session_files)]
    if selected_subjects:
        if project_root is None and not os.environ.get("COPS_PROJECT_ROOT"):
            sibling = ROOT.parent / "cops-data"
            if (sibling / "data" / "human").is_dir():
                project_root = sibling
        project = _project_root(project_root, selected_subjects[0])
        for subject in selected_subjects:
            discovered = _subject_sources(subject, project / "data" / "human")
            if not discovered:
                raise ValueError(f"No experimental MAT files found for {subject}")
            sources.extend(discovered)
    if not sources:
        raise ValueError("Supply one or more subject IDs or session MAT files")

    # Prefer explicitly selected paths, followed by canonical discovery paths.
    unique = []
    seen_paths = set()
    seen_content = set()
    for path, subject, explicit in sources:
        if path in seen_paths:
            continue
        seen_paths.add(path)
        digest = sha256(path)
        if digest not in seen_content:
            unique.append((path, subject, explicit))
            seen_content.add(digest)
    return unique


def _evaluate_recording(recording, ex):
    optical_trials = []
    optical_events = []
    for index, trial in scored_main_trials(ex):
        metrics, events, _ = decode_trial_record(trial, recording.label, index)
        optical_trials.append(metrics)
        optical_events.extend(events)

    # VBL independently summarizes the same scored trial population.
    vbl_trials, vbl_events = extract_vbl(recording.subject, ex, session=recording.label)
    return vbl_trials, vbl_events, optical_trials, optical_events


def generate_frame_report(subjects=None, project_root=None, output_dir=None, *,
                          session_files=None, filename="frame_report.pdf"):
    """Summarize VBL and independent photodiode timing on one PDF page.

    subjects accepts one ID or a sequence of IDs from data/human in the
    selected project. session_files accepts one MAT path or a sequence of
    explicit paths and can be combined with subject discovery. Each recording
    gets a separate table row, with byte-identical copies counted once.

    Pass project_root for subject discovery if the sibling cops-data checkout
    or COPS_PROJECT_ROOT is unavailable. The default destination is
    frame_reports under the working directory.
    """
    name = Path(filename)
    if name.name != str(filename) or name.suffix.casefold() != ".pdf":
        raise ValueError("filename must be a PDF filename without a directory")
    sources = _sources(subjects, project_root, session_files)
    labels = list(_recording_labels(sources))
    records, vbl_trial_tables, vbl_event_tables = [], [], []
    diode_trials, diode_events = [], []
    for recording, (_, _, explicit) in zip(labels, sources):
        ex = _load_ex(recording.path)
        if not isinstance(ex, dict) or "Trials" not in ex:
            if explicit:
                raise ValueError(f"Session MAT has no ex.Trials: {recording.path}")
            continue
        if not scored_main_trials(ex) and not explicit:
            continue
        trials, gaps, optical_trials, optical_runs = _evaluate_recording(recording, ex)
        records.append(recording)
        vbl_trial_tables.append(trials)
        vbl_event_tables.append(gaps)
        diode_trials.extend(optical_trials)
        diode_events.extend(optical_runs)
    if not records:
        raise ValueError("No task recordings with completed and scored main trials were found")

    vbl_trials = pd.concat(vbl_trial_tables, ignore_index=True)
    vbl_events = pd.concat(vbl_event_tables, ignore_index=True)
    vbl_summary = summarize_vbl_trials(vbl_trials, vbl_events)
    output = Path(output_dir if output_dir is not None else "frame_reports").expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    target = output / name
    with TemporaryDirectory(dir=output) as work:
        ready = Path(work) / "report.pdf"
        write_frame_report(ready, records, vbl_summary, vbl_events,
                           pd.DataFrame(diode_trials), pd.DataFrame(diode_events))
        os.replace(ready, target)
    return target


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("subjects", metavar="SUBJECT", nargs="*")
    parser.add_argument("--session-file", action="append", type=Path, dest="session_files",
                        help="Explicit experimental MAT file. Repeat to select multiple recordings.")
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--filename", default="frame_report.pdf")
    print(generate_frame_report(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
