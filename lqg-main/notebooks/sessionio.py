"""Raw CoPs session selection and cached MATLAB modeling export."""

from __future__ import annotations

import atexit
from datetime import date as calendar_date, datetime
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from cops_animals import expand_animals, single_animal


_SESSION_TIME = re.compile(r"^[A-Za-z]+_(\d{1,2})\.(\d{2})")
_GENERATED_SUFFIX = "_modelling_processed.mat"


def normalize_date(date):
    """Normalize common date spellings to the YYYY.MM.DD folder format."""
    raw = str(date).strip()
    if raw.casefold()=="today":
        return calendar_date.today().strftime("%Y.%m.%d")
    compact=re.fullmatch(r"([A-Za-z]{3,9})(\d{1,2})",raw)
    if compact:
        month_text,day_text=compact.groups();parsed=None
        for month_format in ("%b","%B"):
            try:
                parsed=datetime.strptime(
                    f"{month_text} {day_text} {calendar_date.today().year}",
                    f"{month_format} %d %Y",
                )
                break
            except ValueError:
                pass
        if parsed is None:
            raise ValueError(f"Could not interpret date {date!r}")
        return parsed.strftime("%Y.%m.%d")
    value = raw.replace("-", ".").replace("_", ".")
    if not re.fullmatch(r"\d{4}\.\d{2}\.\d{2}(?:.*)?", value):
        raise ValueError(
            f"Could not interpret date {date!r}; use '2026.07.17', 'Jul17', or 'today'"
        )
    return value


def empty_date(value):
    """An unspecified boundary: None, an empty string, or whitespace."""
    return value is None or (isinstance(value, str) and not value.strip())


def resolve_date_range(base_path, animal, date_from, date_to=None, *, source_folder="experimental"):
    """Resolve inclusive bounds; an empty upper means latest available data.

    Discovery is repeated on every call, so newly added sessions are included
    when loading is rerun. This is not a live monitor. Both explicit bounds
    require no filesystem discovery. Empty lower selects the earliest date.
    A sequence of source folders resolves their union, useful for both tasks.
    """
    start = None if empty_date(date_from) else normalize_date(date_from)[:10]
    stop = None if empty_date(date_to) else normalize_date(date_to)[:10]
    for value in (start, stop):
        if value is not None:
            datetime.strptime(value, "%Y.%m.%d")
    if start is not None and stop is not None:
        if stop < start:
            raise ValueError("date_to must not precede date_from")
        return start, stop
    folders = (source_folder,) if isinstance(source_folder, str) else tuple(source_folder)
    if not folders or any(not f or Path(f).name != f for f in folders):
        raise ValueError("source_folder must contain one or more folder names")
    dates = set()
    root = Path(base_path).expanduser()
    for name in expand_animals(animal):
        parent = root/name
        if not parent.is_dir():
            continue
        for path in parent.iterdir():
            if not path.is_dir() or not re.fullmatch(r"\d{4}\.\d{2}\.\d{2}", path.name):
                continue
            try:
                datetime.strptime(path.name, "%Y.%m.%d")
            except ValueError:
                continue
            if (start is not None and path.name < start) or (stop is not None and path.name > stop):
                continue
            for folder in folders:
                try:
                    list_session_files(root, name, path.name, source_folder=folder)
                except FileNotFoundError:
                    continue
                dates.add(path.name)
                break
    if not dates:
        raise FileNotFoundError(f"No available raw sessions for {animal} in {folders} between {start or 'earliest'} and {stop or 'latest'} under {root}")
    return min(dates) if start is None else start, max(dates) if stop is None else stop


def _session_sort_key(path):
    match = _SESSION_TIME.match(path.name)
    if match:
        hour, minute = (int(part) for part in match.groups())
        return (0, hour * 60 + minute, path.name.lower())
    return (1, path.stat().st_mtime, path.name.lower())


def list_session_files(base_path, animal, date, source_folder="experimental"):
    """List raw files; 'both' groups animals and sorts within each animal.

    Session numbers remain animal-specific. Use session_file_table for both-
    animal enumeration, not indices into this combined path list.
    """
    animals = expand_animals(animal)
    if len(animals) > 1:
        files, missing = [], []
        for name in animals:
            try:
                files.extend(list_session_files(base_path, name, date, source_folder=source_folder))
            except FileNotFoundError as exc:
                missing.append(str(exc))
        if not files:
            raise FileNotFoundError("No sessions for either animal: " + "; ".join(missing))
        return files
    animal = animals[0]
    source_folder = str(source_folder).strip()
    if not source_folder or Path(source_folder).name != source_folder:
        raise ValueError("source_folder must be a single folder name")
    folder = Path(base_path) / animal / normalize_date(date) / source_folder
    if not folder.is_dir():
        raise FileNotFoundError(f"Source folder does not exist: {folder}")
    files = [
        path for path in folder.glob("*.mat")
        if not path.name.startswith("dailyLog")
        and "EyeCal" not in path.name
        and not path.name.endswith(_GENERATED_SUFFIX)
        and "hmm_predictions" not in path.name
    ]
    files.sort(key=_session_sort_key)
    if not files:
        raise FileNotFoundError(f"No raw MAT files found in {folder}")
    return files


def select_session_file(base_path, animal, date, session, source_folder="experimental"):
    """Resolve a one-based session after chronological filename sorting."""
    animal = single_animal(animal)
    files = list_session_files(base_path, animal, date, source_folder=source_folder)
    session = int(session)
    if session < 1 or session > len(files):
        raise IndexError(
            f"session={session} is outside 1..{len(files)} for "
            f"{animal}/{normalize_date(date)}"
        )
    return files[session - 1]


def session_file_table(base_path, animal, date, source_folder="experimental"):
    """Return a compact table-like list for checking session numbering."""
    animals = expand_animals(animal)
    if len(animals) > 1:
        rows = []
        for name in animals:
            try:
                rows.extend(session_file_table(base_path, name, date, source_folder=source_folder))
            except FileNotFoundError:
                continue
        if not rows:
            raise FileNotFoundError("No sessions for either selected animal")
        return rows
    animal = animals[0]
    rows = []
    for index, path in enumerate(
        list_session_files(base_path, animal, date, source_folder=source_folder), start=1
    ):
        match = _SESSION_TIME.match(path.name)
        encoded_time = (
            f"{int(match.group(1)):02d}:{int(match.group(2)):02d}"
            if match else ""
        )
        rows.append({
            "animal": animal,
            "session": index,
            "encoded_time": encoded_time,
            "file_name": path.name,
            "size_mb": path.stat().st_size / (1024 ** 2),
            "path": path,
        })
    return rows


def _matlab_quote(path):
    return str(Path(path)).replace("\\", "/").replace("'", "''")


def resolve_matlab_exporter(function_name="exportCoPsTwoTargetLqg"):
    """Find an exporter beside this checkout, never on MATLAB's global path."""
    if not re.fullmatch(r"[A-Za-z]\w*", function_name):
        raise ValueError("function_name must be a MATLAB function identifier")
    notebooks = Path(__file__).resolve().parent
    for directory in (notebooks, notebooks.parent, notebooks.parent.parent):
        candidate = directory / (function_name + ".m")
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Required local MATLAB exporter {function_name}.m was not found "
        f"inside this checkout at {notebooks.parent.parent}; refusing a global-path fallback"
    )


def matlab_exporter_preamble(function_name="exportCoPsTwoTargetLqg", *, path_transform=None):
    """Pin and verify MATLAB function resolution for this one subprocess.

    MATLAB's current directory has priority over addpath. Change directory
    as well, and require absolute input/output paths in the caller. This does
    not call savepath or change the user's saved global MATLAB path. A WSL
    Windows-MATLAB bridge can translate paths using ``path_transform``.
    """
    exporter = resolve_matlab_exporter(function_name)
    translate = (lambda value: value) if path_transform is None else path_transform
    folder = _matlab_quote(translate(exporter.parent))
    expected = _matlab_quote(translate(exporter))
    return (
        f"cd('{folder}'); addpath('{folder}','-begin'); clear {function_name}; "
        f"copsResolvedExporter=which('{function_name}'); "
        f"assert(strcmpi(strrep(copsResolvedExporter,char(92),'/'),'{expected}'),"
        "'CoPs:WrongExporter','Unexpected MATLAB exporter: %s',copsResolvedExporter); "
        "fprintf('Using CoPs exporter: %s\\n',copsResolvedExporter); "
    )


def _modeling_export_trial_count(path):
    """Read the exported trial dimension without loading the large arrays."""
    try:
        from scipy.io import whosmat
    except ImportError as exc:
        raise ImportError(
            "Canonical export naming requires scipy to inspect the MAT file"
        ) from exc
    for name, shape, _ in whosmat(path):
        if name == "x1" and len(shape) >= 1:
            return int(shape[0])
    raise ValueError(f"Could not determine the exported trial count from {path}")


def _modeling_export_include_pre(path):
    """Return whether a cached export was built with pre trials enabled."""
    try:
        from scipy.io import loadmat
        raw = loadmat(path, simplify_cells=True, variable_names=["opts"])
        opts = raw.get("opts", {})
        if isinstance(opts, dict):
            return bool(opts.get("includePreTrials", False))
        value = getattr(opts, "includePreTrials", False)
        return bool(value)
    except Exception:
        # Old exports predate this option and contained main trials only.
        return False


def _modeling_export_format_version(path):
    """Read the scalar exporter schema version, treating legacy files as 0."""
    try:
        from scipy.io import loadmat
        raw = loadmat(path, simplify_cells=True, variable_names=["formatVersion"])
        return int(raw.get("formatVersion", 0))
    except Exception:
        return 0


def _validate_modeling_export(path, *, include_pre_trials, minimum_format_version=None):
    """Validate small schema metadata before accepting/publishing an export."""
    path = Path(path)
    actual = _modeling_export_format_version(path)
    if minimum_format_version is not None and actual < minimum_format_version:
        raise ValueError(
            f"Incompatible modeling export {path}: formatVersion={actual}; "
            f"required >= {minimum_format_version}. Check the resolved MATLAB exporter."
        )
    if _modeling_export_include_pre(path) != bool(include_pre_trials):
        raise ValueError(
            f"Incompatible modeling export {path}: opts.includePreTrials does "
            f"not match requested {bool(include_pre_trials)}"
        )
    if minimum_format_version is not None and minimum_format_version >= 5:
        import numpy as np
        from scipy.io import loadmat
        raw = loadmat(path, simplify_cells=True, variable_names=["trialMeta"])
        meta = raw.get("trialMeta", {})
        n_trials = _modeling_export_trial_count(path)
        for name in ("jointBlockIdx", "jointBlockTrialIdx"):
            values = np.asarray(meta.get(name, []) if isinstance(meta, dict) else [], dtype=float).reshape(-1)
            if (values.size != n_trials or not np.all(np.isfinite(values))
                    or np.any(values < 1) or np.any(values != np.floor(values))):
                raise ValueError(
                    f"Incompatible reward-switch modeling export {path}: "
                    f"trialMeta.{name} must contain one valid positive integer "
                    f"per trial ({n_trials} trials; formatVersion={actual}, required >= 5)"
                )


def _modeling_export_error(path, *, include_pre_trials, minimum_format_version=None):
    try:
        _validate_modeling_export(path, include_pre_trials=include_pre_trials,
                                  minimum_format_version=minimum_format_version)
    except (ValueError, OSError, TypeError) as exc:
        return str(exc)
    return None


def _canonical_export_name(date_label, block_num, trial_num):
    return (
        f"{normalize_date(date_label)}_b{int(block_num):02d}"
        f"_n{int(trial_num)}.mat"
    )


def _publish_without_overwrite(source, destination):
    """Publish a completed file while preserving any existing destination."""
    source = Path(source)
    destination = Path(destination)
    try:
        os.link(source, destination)
    except FileExistsError:
        return False
    except OSError:
        # Some synchronized/network filesystems do not support hard links.
        # Exclusive creation preserves the same no-overwrite guarantee.
        try:
            with source.open("rb") as input_file, destination.open("xb") as output_file:
                shutil.copyfileobj(input_file, output_file, length=8 * 1024 * 1024)
        except FileExistsError:
            return False
        except Exception:
            destination.unlink(missing_ok=True)
            raise
    source.unlink()
    return True


def ensure_modeling_export(
    ex_path,
    output_path=None,
    *,
    output_root=None,
    block_num=None,
    include_pre_trials=True,
    save=True,
    force=False,
    minimum_format_version=None,
    matlab_executable=None,
    timeout_seconds=1800,
):
    """Create or reuse a MATLAB modeling export.

    The export contains both one- and two-target main-task trials on the
    target-step timebase. Target identities are canonicalized once, at trial
    onset, and missing/blink interpolation follows exportCoPsTwoTargetLqg.

    If ``output_root`` and the chronological one-based ``block_num`` are
    supplied, the persistent name is ``<date>_b<block>_n<trials>.mat``, for
    example ``2026.07.17_b01_n120.mat``. Compatible canonical exports are
    reused and never overwritten. By default both ``runPhase='pre'`` and
    ``runPhase='main'`` are exported, while tutorial/fixation trials remain
    excluded. Without ``block_num``, the legacy
    ``<session>_modelling_processed.mat`` name is used. With ``save=False``,
    the export is temporary and removed automatically when Python exits.
    """
    ex_path = Path(ex_path).expanduser().resolve()
    if not ex_path.is_file():
        raise FileNotFoundError(f"Raw ex file does not exist: {ex_path}")
    save = bool(save)
    include_pre_trials = bool(include_pre_trials)
    minimum_format_version = (
        None if minimum_format_version is None else int(minimum_format_version)
    )
    temporary_directory = None
    if output_path is not None and output_root is not None:
        raise ValueError("Specify output_path or output_root, not both")
    if not save and output_path is not None:
        raise ValueError("output_path cannot be combined with save=False")
    if not save:
        temporary_directory = Path(tempfile.mkdtemp(prefix="cops_modelling_"))
        atexit.register(shutil.rmtree, temporary_directory, ignore_errors=True)
        output_path = temporary_directory / (ex_path.stem + _GENERATED_SUFFIX)
    canonical_folder = None
    canonical_date = None
    if save and output_path is None and output_root is not None and block_num is not None:
        if ex_path.parent.name.lower() not in {"experimental", "rewswitches"}:
            raise ValueError(
                "Cannot infer animal/date from EX_PATH; expected it inside "
                "<animal>/<date>/(experimental|rewSwitches). Pass an explicit "
                "output_path."
            )
        animal_label = ex_path.parent.parent.parent.name
        canonical_date = ex_path.parent.parent.name
        canonical_folder = (
            Path(output_root).expanduser().resolve()
            / animal_label
            / canonical_date
        )
        canonical_folder.mkdir(parents=True, exist_ok=True)
        pattern = f"{normalize_date(canonical_date)}_b{int(block_num):02d}_n*.mat"
        existing = sorted(canonical_folder.glob(pattern))
        cache_errors = {path: _modeling_export_error(
            path, include_pre_trials=include_pre_trials,
            minimum_format_version=minimum_format_version,
        ) for path in existing}
        compatible = [path for path in existing if cache_errors[path] is None]
        if len(compatible) > 1:
            raise RuntimeError(
                f"Multiple compatible canonical exports exist for block {block_num}: "
                + ", ".join(path.name for path in compatible)
            )
        if compatible:
            print(f"Reusing canonical modeling export: {compatible[0]}")
            return compatible[0]
        if existing:
            print("Existing canonical export is incompatible; preserving it:")
            for error in cache_errors.values():
                print(error)
        legacy_output_path = canonical_folder / (
            ex_path.stem + _GENERATED_SUFFIX
        )
        if (
            legacy_output_path.is_file() and not force
            and _modeling_export_error(
                legacy_output_path, include_pre_trials=include_pre_trials,
                minimum_format_version=minimum_format_version,
            ) is None
        ):
            trial_num = _modeling_export_trial_count(legacy_output_path)
            canonical_path = canonical_folder / _canonical_export_name(
                canonical_date, block_num, trial_num
            )
            if canonical_path.exists():
                _validate_modeling_export(
                    canonical_path, include_pre_trials=include_pre_trials,
                    minimum_format_version=minimum_format_version,
                )
                print(f"Reusing canonical modeling export: {canonical_path}")
            else:
                shutil.copy2(legacy_output_path, canonical_path)
                print(f"Copied legacy export to canonical name: {canonical_path}")
            return canonical_path
        # Trial count is known only after export, so write to a unique pending
        # directory and atomically give it the canonical name afterward.
        pending_dir = Path(tempfile.mkdtemp(
            prefix="cops_export_pending_", dir=canonical_folder
        ))
        output_path = pending_dir / (ex_path.stem + _GENERATED_SUFFIX)
    elif output_path is None:
        if output_root is None:
            output_path = ex_path.with_name(ex_path.stem + _GENERATED_SUFFIX)
        else:
            # Expected raw layout: <root>/<animal>/<date>/experimental/file.mat
            if ex_path.parent.name.lower() not in {"experimental", "rewswitches"}:
                raise ValueError(
                    "Cannot infer animal/date from EX_PATH; expected it inside "
                    "<animal>/<date>/(experimental|rewSwitches). Pass an explicit "
                    "output_path."
                )
            animal_label = ex_path.parent.parent.parent.name
            date_label = ex_path.parent.parent.name
            output_path = (
                Path(output_root).expanduser().resolve()
                / animal_label
                / date_label
                / (ex_path.stem + _GENERATED_SUFFIX)
            )
    output_path = Path(output_path).expanduser().resolve()
    if ex_path == output_path:
        raise ValueError("The modeling export must not overwrite the raw ex file")
    if (
        not force
        and output_path.is_file()
        and output_path.stat().st_mtime >= ex_path.stat().st_mtime
        and _modeling_export_error(
            output_path, include_pre_trials=include_pre_trials,
            minimum_format_version=minimum_format_version,
        ) is None
    ):
        print(f"Reusing modeling export: {output_path}")
        return output_path

    from cops_matlab import run_matlab_export
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Creating modeling export from: {ex_path}")
    try:
        run_matlab_export(
            "exportCoPsTwoTargetLqg", ex_path, output_path,
            options=dict(timebase="step", modelType="mixed", useEyeTime=True,
                         onlyGoState=True, mainOnly=True, includePreTrials=include_pre_trials,
                         canonicalizeTargets=True, minFiniteFrac=0),
            timeout_seconds=timeout_seconds, matlab_executable=matlab_executable,
        )
    except Exception:
        if canonical_folder is not None:
            shutil.rmtree(output_path.parent, ignore_errors=True)
        raise
    try:
        _validate_modeling_export(
            output_path, include_pre_trials=include_pre_trials,
            minimum_format_version=minimum_format_version,
        )
    except (ValueError, OSError, TypeError):
        if canonical_folder is not None:
            shutil.rmtree(output_path.parent, ignore_errors=True)
        raise
    if canonical_folder is not None:
        trial_num = _modeling_export_trial_count(output_path)
        canonical_path = canonical_folder / _canonical_export_name(
            canonical_date, block_num, trial_num
        )
        if canonical_path.exists() and _modeling_export_error(
            canonical_path, include_pre_trials=include_pre_trials,
            minimum_format_version=minimum_format_version,
        ) is not None:
            shutil.rmtree(output_path.parent, ignore_errors=True)
            raise FileExistsError(
                "The new export has the same canonical trial-count name as an "
                "incompatible existing export, and exports are never overwritten: "
                f"{canonical_path}"
            )
        if _publish_without_overwrite(output_path, canonical_path):
            print(f"Saved modeling export: {canonical_path}")
        else:
            output_path.unlink(missing_ok=True)
            print(f"Reusing canonical modeling export: {canonical_path}")
        shutil.rmtree(output_path.parent, ignore_errors=True)
        output_path = canonical_path
    elif save:
        print(f"Saved modeling export: {output_path}")
    else:
        print(
            f"Created temporary modeling export: {output_path}\n"
            "It will be removed when this Python kernel exits."
        )
    return output_path

