"""Independent empirical VL2 fit/start/score workers.

Only orchestration lives here. Spatial learning, sensory alignment, readout,
and likelihood equations are imported from the frozen production source tree.
Importing this module does not import JAX or read data.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

SCHEMA = "vl2-empirical-worker-v1"
BLOCKED_SCHEMA = "vl2-blocked-task-v1"
PACKAGE = Path(__file__).resolve().parent
LEARNERS = ("positive_evidence", "rescorla_wagner", "pearce_hall", "dual_timescale", "surprise_gated_rw")
FIXED = ("no_learning", "ideal_observer")
DEFAULTS = dict(n_starts=3, block_cycles=4, learner_maxiter=30,
    learner_maxfun=80, maxiter=250, l2=1e-5, likelihood="event_exposure",
    session_weighting="equal", clip_acquisition_loss=True,
    gain_bounds=[0., 5.], eta_bounds=[0., 1.], slow_bounds=[.2, 4.],
    fast_min=1.5, fast_max=None, min_gap=1., weight_bounds=[.25, .75],
    ph_boundary_cycles=4, export_snapshots=True,
    readout_gradient_tolerance=2e-7, learner_gradient_tolerance=1e-7,
    sg_persistence_sec=10., sg_equal_gain_boundary_check=True)


def clean_json(value):
    """Convert scientific values without writing invalid NaN/Infinity JSON."""
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean_json(v) for v in value]
    if hasattr(value, "tolist"):
        return clean_json(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(clean_json(value), indent=2, allow_nan=False)+"\n", encoding="utf8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def digest(value):
    return hashlib.sha256(json.dumps(clean_json(value), sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def config_for(study):
    result = dict(DEFAULTS)
    result.update(study)
    # Older notebook spellings are accepted explicitly, never silently ignored.
    result["maxiter"] = int(study.get("readout_maxiter", result["maxiter"]))
    return result


def bounds_config(config):
    return {key: config[key] for key in ("gain_bounds", "eta_bounds", "slow_bounds",
                                        "fast_min", "fast_max", "min_gap", "weight_bounds")}


def task_directory(run, task):
    model, animal, fold = str(task["model"]), str(task["animal"]), int(task["fold"])
    for value in (model, animal):
        if not value or value in (".", "..") or any(c in value for c in "/\\"):
            raise ValueError("Unsafe animal/model identity")
    if fold < 1:
        raise ValueError("Fold numbers are one-based")
    if task["role"] == "fit":
        start = int(task["start"])
        if start < 1:
            raise ValueError("Start numbers are one-based")
        return Path(run)/"starts"/animal/model/f"fold_{fold:02d}"/f"start_{start:02d}"
    if task["role"] == "fixed":
        return Path(run)/"fixed"/animal/model/f"fold_{fold:02d}"
    if task["role"] == "score":
        return Path(run)/"selected"/animal/model/f"fold_{fold:02d}"
    raise ValueError("Unknown worker role")


def common_signature(design, animal, fold):
    """Execution resource requests do not alter the scientific identity."""
    return digest(dict(study=design["study"], bundle=design["bundle"],
        source_hashes=design.get("source_hashes", {}), animal=animal, fold=int(fold),
        folds=design["folds"][animal]))


def task_signatures(design, task):
    science = common_signature(design,str(task["animal"]),int(task["fold"]))
    return science,digest(dict(common=science,model=task["model"],role=task["role"],start=task.get("start")))


def _blocked_dependencies(row, task):
    """A marker records the unavailable, ordered subset, not a different DAG."""
    missing = row.get("dependencies")
    expected = task.get("dependencies",[])
    return (isinstance(missing,list) and bool(missing)
            and all(isinstance(item,str) for item in missing)
            and len(set(missing)) == len(missing)
            and missing == [item for item in expected if item in missing])


def blocked_result(design, task, dependencies):
    """Dependency markers have the same identity gate as scientific results."""
    science,signature = task_signatures(design,task)
    result = dict(schema=BLOCKED_SCHEMA,status="blocked",signature=signature,
        science_signature=science,run_fingerprint=design["fingerprint"],
        task_id=task["id"],task=task,dependencies=list(dependencies),created_at=utcnow())
    if not _blocked_dependencies(result,task):
        raise ValueError("Blocked dependencies do not match the planned task")
    return result


def _blocked_context(path, run, design, task):
    if run is None or design is None or task is None:
        return False
    run = Path(run).resolve()
    planned = [item for item in design.get("tasks",[]) if item.get("id") == task.get("id")]
    if (planned != [task] or Path(path).resolve() != (task_directory(run,task)/"result.json").resolve()
            or read_json(run/"design.json") != design):
        return False
    scientific = {key:design[key] for key in
                  ("schema","study","bundle_fingerprint","source_hashes","folds")}
    return bool(design.get("fingerprint")) and digest(scientific) == design["fingerprint"]


def _retryable_blocked(row, path, signature, run, design, task):
    """Recognize only signed markers or the exact historical controller sentinel.

    A legacy marker has no provenance of its own. Its narrow migration requires
    the current frozen code and *all* prerequisite result signatures to agree
    with this run, in addition to its task ID, location, and dependency subset.
    It is never an exception for an unsigned fit, failure, or completed result.
    """
    if not _blocked_context(path,run,design,task):
        return False
    if row.get("task_id") != task["id"] or not _blocked_dependencies(row,task):
        return False
    science,_ = task_signatures(design,task)
    if "signature" in row:
        return (row.get("signature") == signature and row.get("schema") == BLOCKED_SCHEMA
                and row.get("science_signature") == science and row.get("task") == task
                and row.get("run_fingerprint") == design["fingerprint"])
    if set(row) != {"status","task_id","dependencies"}:
        return False
    hashes = design["source_hashes"]
    if not {"vl2_worker.py","vl2_cluster.py"}.issubset(hashes):
        return False
    for relative,expected in hashes.items():
        source = (PACKAGE/relative).resolve()
        if (not source.is_relative_to(PACKAGE.resolve()) or not source.is_file()
                or hashlib.sha256(source.read_bytes()).hexdigest() != expected):
            return False
    for identity in task["dependencies"]:
        planned = [item for item in design["tasks"] if item["id"] == identity]
        if len(planned) != 1:
            return False
        dependency = planned[0]
        if dependency["role"] == "prepare":
            path = Path(run)/"prepare_result.json"
            prepared = read_json(path) if path.is_file() else {}
            if (prepared.get("status") != "completed"
                    or prepared.get("fingerprint") != design["fingerprint"]):
                return False
            continue
        if dependency["role"] not in ("fixed","fit","score"):
            return False
        _,expected = task_signatures(design,dependency)
        if _check_result(task_directory(run,dependency)/"result.json",expected) is None:
            return False
    return True


def check_task_result(run, design, task):
    """Validate before either worker execution or controller marker writes."""
    _,signature = task_signatures(design,task)
    return _check_result(task_directory(run,task)/"result.json",signature,
                         run=run,design=design,task=task)


def _host_memory():
    result = {}
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF)
        result["process_peak_rss_bytes"] = int(usage.ru_maxrss)*(1 if sys.platform == "darwin" else 1024)
        result["process_user_cpu_seconds"] = usage.ru_utime
        result["process_system_cpu_seconds"] = usage.ru_stime
    except ImportError:
        pass
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                result["process_rss_bytes"] = int(line.split()[1])*1024
            elif line.startswith("Threads:"):
                result["process_threads"] = int(line.split()[1])
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            _, controllers, relative = line.split(":",2)
            if not controllers or "memory" in controllers.split(","):
                version = 2 if not controllers else 1
                root = Path("/sys/fs/cgroup")/("" if version == 2 else "memory")
                base = root/relative.lstrip("/")
                result["cgroup_memory_scope"] = str(base)
                result["cgroup_version"] = version
                files = (("memory.current","memory_current"),("memory.peak","memory_peak")) if version == 2 else (
                    ("memory.usage_in_bytes","memory_current"),("memory.max_usage_in_bytes","memory_peak"))
                for name, key in files:
                    path = base/name
                    if path.is_file():
                        result["cgroup_"+key+"_bytes"] = int(path.read_text())
                events = base/"memory.events"
                if events.is_file():
                    result["cgroup_memory_events"] = dict((k,int(v)) for k,v in (r.split() for r in events.read_text().splitlines()))
                # The step cgroup need not include sibling Slurm processes.
                # Record the enclosing job's high-water mark when identifiable;
                # never mistake the entire node/WSL root for a job allocation.
                job_id = os.environ.get("SLURM_JOB_ID")
                if job_id:
                    for parent in (base,*base.parents):
                        if parent.name in ("job_"+job_id,"job-"+job_id,"job_"+job_id+".scope"):
                            result["whole_job_cgroup_scope"] = str(parent)
                            for name,key in files:
                                path = parent/name
                                if path.is_file():
                                    result["whole_job_"+key+"_bytes"] = int(path.read_text())
                            break
                break
    except (OSError, ValueError):
        pass
    return result


def resource_sample(gpu=False):
    result = dict(time=utcnow(), **_host_memory())
    result["allocation"] = {key:os.environ[key] for key in (
        "SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE",
        "SLURM_MEM_PER_CPU", "CUDA_VISIBLE_DEVICES") if key in os.environ}
    if gpu:
        if "jax" in sys.modules:
            try:
                stats = sys.modules["jax"].devices("gpu")[0].memory_stats()
                if stats is not None:
                    # Allocator high-water marks can retain short-lived peaks
                    # that phase-level nvidia-smi sampling would miss.
                    result["jax_device_memory_stats"] = {str(k):int(v) for k,v in stats.items()
                                                         if isinstance(v,(int,float)) and math.isfinite(v)}
            except (RuntimeError,AttributeError,TypeError,ValueError):
                pass
        try:
            query = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3)
            own_rows = [row.split(",") for row in query.stdout.splitlines()
                        if row.split(",")[0].strip() == str(os.getpid())]
            own = [float(row[2]) for row in own_rows]
            if own:
                result["process_gpu_memory_bytes"] = int(sum(own)*1024**2)
                own_uuids = {row[1].strip() for row in own_rows}
                device = subprocess.run(["nvidia-smi", "--query-gpu=uuid,utilization.gpu,utilization.memory",
                    "--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=3)
                result["assigned_gpu_utilization"] = [dict(uuid=parts[0].strip(),
                    compute_percent=float(parts[1]),memory_controller_percent=float(parts[2]))
                    for row in device.stdout.splitlines() if (parts:=row.split(","))[0].strip() in own_uuids]
                result["gpu_utilization_scope"] = "assigned devices, not attributed solely to this process"
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
    return result


class Monitor:
    def __init__(self, run, task, *, gpu=False):
        identity = str(task.get("id", f"{task['role']}_{task['animal']}_{task['model']}_{task['fold']}_{task.get('start',0)}"))
        if any(c in identity for c in "/\\"):
            raise ValueError("Unsafe task ID")
        self.path = Path(run)/"progress"/(identity+".json")
        self.task, self.gpu = task, gpu
        self.started, self.samples, self.timings = time.perf_counter(), [], {}

    def event(self, phase, **values):
        sample = resource_sample(self.gpu)
        self.samples.append(dict(phase=phase, **sample))
        record = dict(schema=SCHEMA, task=self.task, phase=phase, updated_at=utcnow(),
            elapsed_seconds=time.perf_counter()-self.started, resource=sample, **values)
        atomic_json(self.path, record)
        print(json.dumps(clean_json(record), allow_nan=False), flush=True)

    @contextmanager
    def phase(self, name, **values):
        self.event(name, **values)
        started = time.perf_counter()
        try:
            yield
        finally:
            self.timings[name] = self.timings.get(name,0.)+time.perf_counter()-started

    def summary(self):
        self.samples.append(dict(phase="final_resource_sample",**resource_sample(self.gpu)))
        return dict(samples=self.samples, phase_seconds=self.timings,
                    total_seconds=time.perf_counter()-self.started)


def fold_data(bundle, animal, fold, core, config, *, training_only=False):
    import numpy as np
    prepared = bundle["prepared"]
    matches = [row for row in bundle["folds"] if int(row["fold"]) == int(fold) and str(row.get("animal", animal)) == str(animal)]
    if len(matches) != 1:
        raise ValueError("Requested animal/fold is not unique in the input bundle")
    selected = matches[0]
    train, test = np.asarray(selected["train"],bool), np.asarray(selected["test"],bool)
    frame = prepared["frame"]
    if train.shape != (len(frame),) or test.shape != train.shape or np.any(train & test) or not train.any() or (not test.any() and not training_only):
        raise ValueError("Invalid or overlapping fold masks")
    if "animal" in frame and set(frame.loc[train|test,"animal"].astype(str)) != {str(animal)}:
        raise ValueError("Worker bundle mixes animals; load only the requested animal")
    arrays, scaling = core.static_arrays(frame,train)
    arrays["clip_acquisition_loss"] = np.asarray(bool(config["clip_acquisition_loss"]))
    weight = np.ones(len(frame))
    if config["session_weighting"] == "equal":
        sizes = frame.groupby("session_id", observed=True)["session_id"].transform("size").to_numpy(float)
        weight = 1./sizes
        weight /= np.mean(weight[train])
    elif config["session_weighting"] != "time":
        raise ValueError("session_weighting must be equal or time")
    fit_weight = weight*train
    mass = float(np.sum(fit_weight[:,None,None]*arrays["xi"]))
    if not math.isfinite(mass) or mass <= 0:
        raise ValueError("No positive training posterior mass")
    active = tuple(bool(np.any(train[a:b])) for a,b in prepared["session_ranges"])
    return dict(prepared=prepared,frame=frame,train=train,test=test,arrays=arrays,scaling=scaling,
                weight=weight,fit_weight=fit_weight,mass=mass,active=active,fold=selected)


def _coordinate_start(core, model, start, config):
    import numpy as np
    bounds, starts = core.learner_coordinates(model, **bounds_config(config))
    if not 1 <= int(start) <= len(starts):
        raise ValueError("This study exposes the three deterministic production starts only")
    coordinates = np.asarray(starts[int(start)-1],float)
    # Preserve the moderate start's fast gain while avoiding the .5 kink.
    if model == "dual_timescale" and abs(coordinates[0]-.5) < 1e-12:
        physical = core.decode_parameters(model, coordinates, **bounds_config(config))
        coordinates[0] = np.clip(coordinates[0]+.01, *bounds[0])
        lower = max(config["fast_min"], coordinates[0]+config["min_gap"])
        ceiling = float(config["gain_bounds"][1] if config.get("fast_max") is None else config["fast_max"])
        coordinates[1] = (physical["alpha_fast"]-lower)/(ceiling-lower) if ceiling > lower else 0.
    return np.asarray(bounds,float), coordinates


def projected_gradient(point, gradient, bounds):
    import numpy as np
    point, result, bounds = np.asarray(point),np.asarray(gradient,float).copy(),np.asarray(bounds)
    result[bounds[:,0] == bounds[:,1]] = 0.
    result[((point <= bounds[:,0]+1e-8)&(result > 0))|((point >= bounds[:,1]-1e-8)&(result < 0))] = 0.
    return result


def _learner_projection(model, point, gradient, bounds, forward, theta, core, config):
    if model != "surprise_gated_rw":
        return projected_gradient(point, gradient, bounds)
    from vlfitting_sg_adapter import physical_triangle_projection
    parameters = core.decode_parameters(model,point,**bounds_config(config))
    _,physical_gradient = forward.physical_evaluate(point,theta)
    return physical_triangle_projection([parameters["gain_base"],parameters["gain_high"]],
        physical_gradient,config["gain_bounds"])


def _check_result(path, signature, *, run=None, design=None, task=None):
    if not Path(path).is_file():
        return None
    row = read_json(path)
    if (isinstance(row,dict) and row.get("status") == "blocked"
            and _retryable_blocked(row,path,signature,run,design,task)):
        return None
    if not isinstance(row,dict) or row.get("status") == "blocked":
        raise ValueError(f"Incompatible existing result: {path}")
    if row.get("signature") != signature:
        raise ValueError(f"Incompatible existing result: {path}")
    if row.get("status") != "completed":
        return None
    if not math.isfinite(float(row["training_objective"])):
        raise ValueError(f"Nonfinite completed objective: {path}")
    return row


def _bound_flags(model, params, config):
    flags = []
    domains = {"alpha":config["gain_bounds"],"eta":config["eta_bounds"],
        "gain_base":config["gain_bounds"],"gain_high":config["gain_bounds"],
        "alpha_slow":config["slow_bounds"],"alpha_fast":[config["fast_min"],
            config["gain_bounds"][1] if config.get("fast_max") is None else config["fast_max"]],
        "fast_weight":config["weight_bounds"]}
    for name,value in params.items():
        if name in domains and min(abs(value-float(edge)) for edge in domains[name]) < 1e-4:
            flags.append(name+"_at_boundary")
    if model == "dual_timescale" and params["alpha_fast"]-params["alpha_slow"] < config["min_gap"]+1e-4:
        flags.append("fast_slow_gap_at_minimum")
    if model == "pearce_hall" and params["alpha"] < .75:
        flags.append("low_gain_eta_weak_identification")
    if model == "surprise_gated_rw" and abs(params["gain_high"]-params["gain_base"]) < 1e-4:
        flags.append("equal_gains_nested_rw")
    if model == "surprise_gated_rw" and params["gain_base"] < 1e-4:
        flags.append("near_zero_baseline_boost_weakly_identified")
    return flags


def _optimize_candidate(data, model, coordinates, bounds, theta, config, core, output, monitor,
                        signature, *, label="free", cycles_override=None):
    import numpy as np
    from scipy.optimize import minimize
    prepared, arrays, weight = data["prepared"],data["arrays"],data["fit_weight"]
    options, bounds = bounds_config(config),np.asarray(bounds,float)
    checkpoint = Path(output)/(label+"_checkpoint.json")
    cycles, traces = [], []
    if checkpoint.exists():
        saved = read_json(checkpoint)
        if saved["signature"] != signature:
            raise ValueError("Candidate checkpoint does not match this study/task")
        coordinates,theta = np.asarray(saved["coordinates"],float),np.asarray(saved["theta"],float)
        cycles,traces = saved["cycles"],saved["trace"]
    lower, span = bounds[:,0],bounds[:,1]-bounds[:,0]
    free = span > 0
    if not free.any():
        raise ValueError("Learner optimization needs at least one free coordinate")
    coordinates = np.clip(coordinates,bounds[:,0],bounds[:,1])
    cache = OrderedDict()
    def values_for(point):
        key = tuple(map(float,point))
        if key not in cache:
            params = core.decode_parameters(model,point,**options)
            cache[key] = core.replay_aligned(prepared,model,params,active_sessions=data["active"])
            while len(cache) > 2:
                cache.popitem(last=False)
        return cache[key]
    with monitor.phase(label+"_initial_readout",model=model):
        values = values_for(coordinates)
        fitted = core.fit_readout(arrays,values,weight,initial=theta,maxiter=config["maxiter"],
            readout_backend="jax",likelihood=config["likelihood"],l2=config["l2"])
    theta = np.asarray(fitted["theta"],float)
    forward = core._forward_learner_objective(model,prepared,arrays,weight,options,config["likelihood"],config["l2"])
    budget = int(cycles_override if cycles_override is not None else config["block_cycles"])
    def save_state():
        atomic_json(checkpoint,dict(schema=SCHEMA,signature=signature,coordinates=coordinates,
            parameters=core.decode_parameters(model,coordinates,**options),theta=theta,
            objective=fitted["objective"],cycles=cycles,trace=traces,label=label))
    save_state()
    joint_converged = False
    if cycles:
        _, resumed_gradient = forward(coordinates,theta)
        joint_converged = (float(np.max(np.abs(_learner_projection(model,coordinates,resumed_gradient,bounds,forward,theta,core,config)))) < config["learner_gradient_tolerance"]
            and fitted["readout_projected_gradient_max"] < config["readout_gradient_tolerance"])
    for cycle in range(len(cycles)+1,budget+1):
        if joint_converged:
            break
        old_objective = float(fitted["objective"])
        old_theta,old_point = theta.copy(),coordinates.copy()
        monitor.event(label+"_learner",cycle=cycle,parameters=core.decode_parameters(model,coordinates,**options),objective=old_objective)
        evaluations = []
        def fun(unit):
            point = lower.copy()
            point[free] = lower[free]+np.asarray(unit)*span[free]
            clock = time.perf_counter()
            value, gradient = forward(point,theta)
            row = dict(label=label,cycle=cycle,evaluation=len(traces)+1,
                coordinates=point.tolist(),parameters=core.decode_parameters(model,point,**options),
                objective=float(value),gradient=np.asarray(gradient).tolist(),seconds=time.perf_counter()-clock)
            if not np.isfinite(value) or not np.isfinite(gradient).all():
                raise FloatingPointError("Nonfinite learner objective/gradient")
            traces.append(row)
            evaluations.append(row)
            with (Path(output)/"evaluations.jsonl").open("a",encoding="utf8") as stream:
                stream.write(json.dumps(clean_json(row),allow_nan=False)+"\n")
            print("LEARNER: "+json.dumps(clean_json(row)),flush=True)
            # Scale the COMPLETE objective, including its unchanged L2 term.
            return float(value)*data["mass"],np.asarray(gradient)[free]*span[free]*data["mass"]
        if model == "surprise_gated_rw" and free.all():
            # Optimize the physical triangle directly. The box transform is
            # singular at base=high=upper and could falsely certify convergence.
            lo,hi = map(float,config["gain_bounds"])
            sg_evaluations = []
            sg_iterations = [0]
            class SGEvaluationBudgetReached(Exception):
                pass
            def physical_to_point(unit):
                base,high = lo+(hi-lo)*np.asarray(unit,float)
                # SLSQP may probe outside its linear constraint; the analytic
                # recurrence is still defined there during line search.
                fraction = (high-base)/(hi-base) if hi-base > 1e-14 else 0.
                return np.array([base,fraction])
            def physical_fun(unit):
                if len(sg_evaluations) >= int(config["learner_maxfun"]):
                    raise SGEvaluationBudgetReached()
                physical = lo+(hi-lo)*np.asarray(unit,float)
                point = physical_to_point(unit)
                physical_value,physical_gradient = forward.at_physical(physical,theta)
                if not np.isfinite(physical_value) or not np.isfinite(physical_gradient).all():
                    raise FloatingPointError("Nonfinite SG physical objective/gradient")
                row = dict(label=label,cycle=cycle,evaluation=len(traces)+1,
                    coordinates=point.tolist(),parameters=dict(gain_base=float(physical[0]),gain_high=float(physical[1])),
                    objective=float(physical_value),physical_gradient=np.asarray(physical_gradient).tolist())
                traces.append(row)
                sg_evaluations.append(dict(unit=np.asarray(unit,float).copy(),value=float(physical_value)))
                with (Path(output)/"evaluations.jsonl").open("a",encoding="utf8") as stream:
                    stream.write(json.dumps(clean_json(row),allow_nan=False)+"\n")
                print("LEARNER: "+json.dumps(clean_json(row)),flush=True)
                return physical_value*data["mass"],physical_gradient*(hi-lo)*data["mass"]
            physical = core.decode_parameters(model,coordinates,**options)
            initial_unit = (np.array([physical["gain_base"],physical["gain_high"]])-lo)/(hi-lo)
            def count_iteration(unit):
                sg_iterations[0] += 1
            try:
                optimized = minimize(physical_fun,initial_unit,jac=True,method="SLSQP",
                    bounds=[(0.,1.),(0.,1.)],constraints=[dict(type="ineq",
                        fun=lambda unit:unit[1]-unit[0],jac=lambda unit:np.array([-1.,1.]))],
                    callback=count_iteration,
                    options=dict(maxiter=int(config["learner_maxiter"]),ftol=1e-8))
            except SGEvaluationBudgetReached:
                from scipy.optimize import OptimizeResult
                feasible = [r for r in sg_evaluations if r["unit"][1] >= r["unit"][0]-1e-10]
                if not feasible:
                    raise ValueError("SG evaluation budget exhausted before a feasible evaluation")
                best = min(feasible,key=lambda r:r["value"])
                optimized = OptimizeResult(x=best["unit"],success=False,
                    message="SG learner_maxfun evaluation budget reached; retaining best feasible probe",
                    nit=sg_iterations[0],nfev=len(sg_evaluations))
            from vlfitting_sg_adapter import physical_triangle_projection
            physical_solution = lo+(hi-lo)*optimized.x
            projected_solution = physical_solution-physical_triangle_projection(physical_solution,np.zeros(2),(lo,hi))
            if np.max(np.abs(projected_solution-physical_solution)) > 1e-5:
                raise ValueError("SG optimizer returned a materially infeasible gain pair")
            proposal = physical_to_point((projected_solution-lo)/(hi-lo))
            # Round-off only; never accept a physically invalid proposal.
            proposal[1] = np.clip(proposal[1],0.,1.)
        else:
            optimized = minimize(fun,(coordinates[free]-lower[free])/span[free],jac=True,
                method="L-BFGS-B",bounds=[(0.,1.)]*int(free.sum()),options=dict(
                    maxiter=int(config["learner_maxiter"]),maxfun=int(config["learner_maxfun"]),
                    maxls=20,ftol=1e-10,gtol=data["mass"]*1e-8))
            proposal = lower.copy()
            proposal[free] = lower[free]+optimized.x*span[free]
        with monitor.phase(label+"_readout_refit",cycle=cycle):
            proposed_values = values_for(proposal)
            proposed = core.fit_readout(arrays,proposed_values,weight,initial=theta,
                maxiter=config["maxiter"],readout_backend="jax",likelihood=config["likelihood"],l2=config["l2"])
        accepted = float(proposed["objective"]) <= old_objective+1e-12
        if accepted:
            coordinates,values,fitted = proposal,proposed_values,proposed
            theta = np.asarray(fitted["theta"],float)
        value,gradient = forward(coordinates,theta)
        projection = _learner_projection(model,coordinates,gradient,bounds,forward,theta,core,config)
        record = dict(cycle=cycle,accepted=bool(accepted),objective=float(fitted["objective"]),
            improvement=old_objective-float(fitted["objective"]),
            parameters=core.decode_parameters(model,coordinates,**options),
            learner_optimizer_success=bool(optimized.success),learner_message=str(optimized.message),
            learner_iterations=int(optimized.nit),learner_evaluations=int(optimized.nfev),
            learner_coordinate_gradient=np.asarray(gradient).tolist(),
            learner_projected_gradient_max=float(np.max(np.abs(projection))),
            readout_optimizer_success=bool(fitted["success"]),readout_message=str(fitted["message"]),
            readout_projected_gradient_max=float(fitted["readout_projected_gradient_max"]),
            objective_replay_abs_error=abs(float(value)-float(fitted["objective"])),
            theta_change=float(np.max(np.abs(theta-old_theta))),
            coordinate_change=float(np.max(np.abs(coordinates-old_point))))
        cycles.append(record)
        if model == "surprise_gated_rw":
            record["learner_gradient_space"] = "physical_gain_triangle"
            record["learner_physical_gradient"] = forward.physical_evaluate(coordinates,theta)[1].tolist()
            record["learner_optimizer_method"] = "SLSQP_physical_triangle" if free.all() else "L-BFGS-B_equal_gain_boundary"
        save_state()
        monitor.event(label+"_cycle_finished",**record)
        joint_converged = (record["learner_projected_gradient_max"] < config["learner_gradient_tolerance"]
            and record["readout_projected_gradient_max"] < config["readout_gradient_tolerance"])
        if joint_converged:
            break
    nll = float(core.likelihoods.transition_nll(core.transition_rates(theta,arrays,values),arrays["xi"],
        arrays["duration"],weight=weight,likelihood=config["likelihood"]))
    return dict(parameters=core.decode_parameters(model,coordinates,**options),coordinates=coordinates.tolist(),
        theta=theta.tolist(),training_objective=float(fitted["objective"]),training_nll=nll,
        optimizer_success=bool(fitted["success"]),optimizer_message=str(fitted["message"]),
        readout_projected_gradient_max=float(fitted["readout_projected_gradient_max"]),
        learner_optimizer_success=all(row["learner_optimizer_success"] for row in cycles),
        joint_gradient_converged=bool(joint_converged),convergence=cycles,selected_variant=label,
        learner_cycles=len(cycles),trace=traces)


def fit_start(data,model,start,config,core,output,monitor,signature,initial_theta=None):
    import numpy as np
    from vlfitting_sg_adapter import canonical_model
    model = canonical_model(model)
    if model not in LEARNERS:
        raise ValueError("Only associative learning families have independent start jobs")
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    bounds,coordinates = _coordinate_start(core,model,start,config)
    theta = None if initial_theta is None else np.asarray(initial_theta,float).copy()
    if theta is not None:
        theta[[1,5,10]] = np.maximum(theta[[1,5,10]],.5)
    result = _optimize_candidate(data,model,coordinates,bounds,theta,config,core,output,monitor,signature)
    # A boundary candidate belongs to PH; no standalone or hidden RW fit runs.
    if model == "pearce_hall" and int(start) == 1 and float(config["eta_bounds"][0]) == 0.:
        boundary_bounds = bounds.copy()
        boundary_bounds[1] = 0.
        boundary_point = np.asarray(result["coordinates"],float)
        boundary_point[1] = 0.
        boundary = _optimize_candidate(data,model,boundary_point,boundary_bounds,
            np.asarray(result["theta"],float),config,core,output,monitor,signature,
            label="eta_zero_boundary",cycles_override=config["ph_boundary_cycles"])
        free_summary = {k:result[k] for k in ("training_objective","parameters","joint_gradient_converged")}
        boundary_summary = {k:boundary[k] for k in free_summary}
        if boundary["training_objective"] < result["training_objective"]:
            result = boundary
        result["ph_boundary_check"] = dict(free=free_summary,eta_zero=boundary_summary)
    if model == "surprise_gated_rw" and int(start) == 1 and config.get("sg_equal_gain_boundary_check",True):
        boundary_bounds = bounds.copy()
        boundary_bounds[1] = 0.
        boundary_point = np.asarray(result["coordinates"],float).copy()
        boundary_point[1] = 0.
        boundary = _optimize_candidate(data,model,boundary_point,boundary_bounds,
            np.asarray(result["theta"],float),config,core,output,monitor,signature,
            label="equal_gain_rw_boundary",cycles_override=config.get("sg_boundary_cycles",config["block_cycles"]))
        free_summary = {k:result[k] for k in ("training_objective","parameters","joint_gradient_converged")}
        boundary_summary = {k:boundary[k] for k in free_summary}
        if boundary["training_objective"] < result["training_objective"]:
            result = boundary
        result["sg_boundary_check"] = dict(free=free_summary,equal_gain_rw=boundary_summary)
    result["initial_coordinates"] = coordinates.tolist()
    result["initial_parameters"] = core.decode_parameters(model,coordinates,**bounds_config(config))
    if model == "surprise_gated_rw":
        result["sg_persistence_sec"] = float(config["sg_persistence_sec"])
        result["sg_persistence_clock"] = "observed_nonrefractory_nonzero_tracking_cue_exposure_seconds"
    result["review_flags"] = _bound_flags(model,result["parameters"],config)
    if not result["optimizer_success"]:
        result["review_flags"].append("readout_optimizer")
    if not result["learner_optimizer_success"]:
        result["review_flags"].append("learner_optimizer")
    if not result["joint_gradient_converged"]:
        result["review_flags"].append("joint_gradient_tolerance_not_reached")
    return result


def choose_start(records, expected_starts):
    """Selection is exclusively by training objective, never held-out metrics."""
    present = {int(row["start"]):row for row in records if row.get("status") == "completed"}
    if set(present) != set(range(1,int(expected_starts)+1)):
        raise ValueError("All configured starts must finish before winner selection")
    for row in present.values():
        if not math.isfinite(float(row["training_objective"])):
            raise ValueError("A completed start has a nonfinite training objective")
    return min(present.values(),key=lambda row:(float(row["training_objective"]),int(row["start"])))


def write_predictions(path, data, model, fold, theta, values, core, metadata):
    import numpy as np
    selected,frame = data["test"],data["frame"]
    part = core._prediction_table(frame,data["arrays"],values,np.asarray(theta),selected,model,fold,data["weight"])
    probability = part[["conditional_xi_"+a+b for a in "LRN" for b in "LRN"]].to_numpy(float).reshape(-1,3,3)
    ids = (frame["global_row_id"].to_numpy(int) if "global_row_id" in frame else np.arange(len(frame)))[selected]
    destination = Path(path)
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary = destination.with_name(destination.name+f".{os.getpid()}.tmp.npz")
    np.savez_compressed(temporary,global_row_id=ids,probability=probability,
        values=part[["value_left_z","value_right_z"]].to_numpy(float),weight=part.weight.to_numpy(float))
    temporary.replace(destination)
    atomic_json(destination.with_suffix(".json"),dict(schema=SCHEMA,model=model,fold=int(fold),
        n_rows=len(part),sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),**metadata))
    return part


def load_prediction_table(path, bundle):
    """Restore the standard diagnostic table from shared observations + compact P."""
    import numpy as np
    import pandas as pd
    frame = bundle["prepared"]["frame"]
    metadata = read_json(Path(path).with_suffix(".json"))
    with np.load(path,allow_pickle=False) as saved:
        row_ids,probability,values,weight = (saved[k] for k in ("global_row_id","probability","values","weight"))
    source_ids = frame["global_row_id"] if "global_row_id" in frame else np.arange(len(frame))
    index = pd.Index(source_ids)
    if index.has_duplicates:
        raise ValueError("Shared observations have duplicate global row identities")
    positions = index.get_indexer(row_ids)
    if np.any(positions < 0):
        raise ValueError("Prediction archive references unknown observation rows")
    current = frame.iloc[positions]
    keys = [k for k in ("animal","dataset","session_id","date","block","trial","step",
        "step_onset_abs","duration_sec","target_visibility") if k in current]
    part = current[keys].copy().reset_index(drop=True)
    part["model"],part["fold"],part["weight"] = metadata["model"],metadata["fold"],weight
    part["value_left_z"],part["value_right_z"] = values[:,0],values[:,1]
    mapping = {"bout_age_left_sec":"previous_bout_age_left_sec","bout_age_right_sec":"previous_bout_age_right_sec"}
    for stem in ("reward_distance","gaze_distance"):
        for target in ("left","right"):
            mapping[f"{stem}_{target}_deg"] = f"latency_aligned_{stem}_{target}_deg"
    for destination,source in mapping.items():
        if source in current:
            part[destination] = current[source].to_numpy()
    xi = current[["choice_xi_"+a+b for a in "LRN" for b in "LRN"]].to_numpy(float).reshape(-1,3,3)
    origin = xi.sum(axis=2)
    for i,a in enumerate("LRN"):
        for j,b in enumerate("LRN"):
            part["observed_xi_"+a+b] = xi[:,i,j]
            part["conditional_xi_"+a+b] = probability[:,i,j]
            part["predicted_xi_"+a+b] = origin[:,i]*probability[:,i,j]
    return part


def _export_snapshots(run, task, bundle, data, result, monitor, *, expected_values_by_session=None):
    if not result.get("parameters") and task["model"] not in FIXED:
        raise ValueError("Snapshot reconstruction needs exact selected parameters")
    from vl2_snapshots import export_trial_checkpoints
    selected = data["test"]
    outputs = []
    parameters = dict(result["parameters"])
    if task["model"] == "ideal_observer":
        # The ideal belief is archived with the bundle's exact preparation
        # settings, rather than assuming the inspector's default threshold.
        parameters.update({key: bundle["manifest"]["config"].get(key, default)
            for key, default in (("threshold_sd_points", 40.),
                                 ("reward_rate_scale", 1.), ("prior_sd_deg", None))})
    sessions = {str(s["session_id"]):s for s in bundle["sessions"]}
    for index,(a,b) in enumerate(data["prepared"]["session_ranges"]):
        if not selected[a:b].any():
            continue
        sid = str(data["frame"].iloc[a].session_id)
        destination = Path(run)/"snapshots"/task["animal"]/task["model"]/f"fold_{int(task['fold']):02d}"/sid
        with monitor.phase("snapshots",session_id=sid):
            expected = None if expected_values_by_session is None else expected_values_by_session[sid]
            exported = export_trial_checkpoints(data["prepared"]["histories"][index],task["model"],
                parameters,destination,session=sessions[sid],expected_values=expected,provenance=dict(
                    fit_type="out_of_fold",animal=task["animal"],fold=int(task["fold"]),
                    signature=result["signature"],precision=data["prepared"]["histories"][index].get("jax_precision")),
                persistence_sec=float(result.get("config",{}).get("sg_persistence_sec",10.)))
            if expected is not None and exported.get("validation",{}).get("fitted_engine_parity") is not True:
                raise ValueError("Selected-fit snapshot cache lacks validated fitted-engine parity: "+sid)
            outputs.append(exported)
    return outputs


def _save_score(run, task, result, bundle, data, core, monitor, config):
    import numpy as np
    # Preserve the historical helper API for callers passing the frozen core
    # module directly, as well as the normal already-adapted worker path.
    if not hasattr(core,"replay_history"):
        from vlfitting_sg_adapter import CoreAdapter
        core = CoreAdapter(core,config)
    model = task["model"]
    from vl2_inputs import load_bundle
    heldout_ids = list(data["frame"].loc[data["test"],"session_id"].astype(str).unique())
    with monitor.phase("loading_heldout_histories"):
        heldout_bundle = load_bundle(bundle["_bundle_path"],session_ids=heldout_ids,
            verify=True,load_histories=True,load_sessions=bool(config["export_snapshots"]))
    expected_values_by_session = {}
    with monitor.phase("heldout_replay"):
        if model in FIXED:
            values = bundle["no_learning_values"] if model == "no_learning" else bundle["ideal_values"]
        else:
            import vlfitting_learners as learners
            prepared = heldout_bundle["prepared"]
            aligned_parts = []
            # Reuse this one fitted-engine replay both for scoring and for the
            # CPU checkpoint parity check. Retain only transient N x 2 target
            # values, never time x spatial-grid fields or a second JAX replay.
            for history,(alignment,rows),(begin,end) in zip(
                    prepared["histories"],prepared["operators"],prepared["session_ranges"]):
                raw = np.asarray(core.replay_history(model,result["parameters"],
                    history,engine=prepared["engine"]))
                aligned_parts.append(core._alignment_values(raw,alignment,rows))
                if config["export_snapshots"]:
                    sid = str(prepared["frame"].iloc[begin].session_id)
                    if sid in expected_values_by_session:
                        raise ValueError("Duplicate physical session during snapshot parity replay: "+sid)
                    expected_values_by_session[sid] = raw
            small_values = np.concatenate(aligned_parts)
            if np.any(~np.isfinite(small_values)):
                raise ValueError("Selected learner produced missing held-out values")
            import pandas as pd
            positions = pd.Index(data["frame"].global_row_id).get_indexer(heldout_bundle["prepared"]["frame"].global_row_id)
            if np.any(positions < 0):
                raise ValueError("Held-out replay does not match the shared score rows")
            values = np.zeros((len(data["frame"]),2))
            values[positions] = small_values
    path = Path(run)/"predictions"/task["animal"]/model/f"fold_{int(task['fold']):02d}.npz"
    with monitor.phase("prediction_archive"):
        part = write_predictions(path,data,model,int(task["fold"]),result["theta"],values,core,
            dict(signature=result["signature"],fit_type="out_of_fold",animal=task["animal"],
                 selected_start=result.get("start"),scaling=data["scaling"]))
        import vlfitting_plot as plots
        fit = dict(schema=core.SCHEMA,config={**config,"evaluation":"cross_validated"},predictions=part)
        result["heldout_metrics"] = plots.cross_entropy_table(fit).to_dict("records")
        result["trial_r2"] = plots.trial_count_r2_table(fit)[0].to_dict("records")
        result["prediction_archive"] = str(path.relative_to(run))
        result["n_heldout_rows"] = len(part)
    if config["export_snapshots"]:
        snapshot_data = dict(prepared=heldout_bundle["prepared"],frame=heldout_bundle["prepared"]["frame"],
                             test=np.ones(len(heldout_bundle["prepared"]["frame"]),bool))
        result["snapshot_indexes"] = _export_snapshots(run,task,heldout_bundle,snapshot_data,result,monitor,
            expected_values_by_session=expected_values_by_session if model not in FIXED else None)
    return result


def run_task(run, task_id, *, device=None):
    """Controller entry point. A resource profile never changes science."""
    run = Path(run).resolve()
    design = read_json(run/"design.json")
    tasks = design.get("tasks") or read_json(run/"tasks.json")
    if isinstance(tasks,dict):
        tasks = tasks.get("tasks", list(tasks.values()))
    matches = [row for row in tasks if str(row.get("id",row.get("index"))) == str(task_id)]
    if len(matches) != 1:
        raise ValueError("Task ID is absent or ambiguous")
    task = matches[0]
    output = task_directory(run,task)
    output.mkdir(parents=True,exist_ok=True)
    config = config_for(design["study"])
    science_signature,signature = task_signatures(design,task)
    result_path = output/"result.json"
    resumed = _check_result(result_path,signature,run=run,design=design,task=task)
    if resumed is not None:
        print(json.dumps(dict(status="completed",resumed=True,path=str(result_path))),flush=True)
        return resumed
    requested = device or ("cpu" if task["role"] == "fixed" else "gpu")
    if requested not in ("cpu","gpu"):
        raise ValueError("Worker device must be explicitly cpu or gpu")
    os.environ["JAX_PLATFORMS"] = "cpu" if requested == "cpu" else "cuda"
    os.environ["JAX_ENABLE_X64"] = "true"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ.setdefault("MPLBACKEND","Agg")
    source = PACKAGE/"src"
    if source.is_dir():
        sys.path.insert(0,str(source))
    monitor = Monitor(run,task,gpu=requested == "gpu")
    import signal
    previous_handlers = {}
    def interrupted(signum, _frame):
        raise InterruptedError(f"Scheduler/process signal {signum}; resume from saved cycle checkpoint")
    for name in ("SIGUSR1","SIGTERM"):
        number = getattr(signal,name,None)
        if number is not None:
            previous_handlers[number] = signal.signal(number,interrupted)
    try:
        monitor.event("initializing")
        import numpy as np
        import vlfitting_runtime as runtime
        runtime_info = runtime.configure_jax(device=requested,preallocate=False,
            cache_dir=os.environ.get("VLRECOVER_JAX_CACHE_DIR"))
        import importlib.metadata
        import platform
        runtime_info["python_version"] = platform.python_version()
        runtime_info["host_platform"] = platform.platform()
        runtime_info["package_versions"] = {}
        for name in ("jax","jaxlib","numpy","scipy","pandas","joblib","matplotlib"):
            try: runtime_info["package_versions"][name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError: runtime_info["package_versions"][name] = None
        if runtime_info["platform"] != requested:
            raise RuntimeError("Requested GPU was not selected; no silent CPU fallback")
        import vlfitting as core
        from vlfitting_sg_adapter import CoreAdapter
        core = CoreAdapter(core,config)
        from vl2_inputs import load_bundle
        bundle_path = Path(os.environ.get("VL2_BUNDLE_ROOT",design["bundle"]["path"]))
        if not bundle_path.is_absolute():
            bundle_path = run/bundle_path
        if bundle_path.is_file():
            bundle_path = bundle_path.parent
        raw_manifest = read_json(bundle_path/"bundle.json")
        manifest_hash = design["bundle"].get("manifest_sha256")
        if manifest_hash and hashlib.sha256((bundle_path/"bundle.json").read_bytes()).hexdigest() != manifest_hash:
            raise ValueError("Input bundle manifest changed since planning")
        session_ids = [row["session_id"] for row in raw_manifest["sessions"] if str(row["animal"]) == str(task["animal"])]
        if not session_ids:
            raise ValueError("Animal has no sessions in bundle")
        if task["role"] == "fit":
            fold_rows = [row for row in design["folds"][task["animal"]] if int(row["fold"]) == int(task["fold"])]
            if len(fold_rows) != 1:
                raise ValueError("Training fold is absent from the run manifest")
            heldout = set(fold_rows[0].get("heldout_groups",fold_rows[0].get("heldout",[])))
            session_ids = [sid for sid in session_ids if sid not in heldout]
        with monitor.phase("loading_inputs"):
            bundle = load_bundle(bundle_path,session_ids=session_ids,verify=True,
                load_histories=task["role"] == "fit",load_sessions=False)
            bundle["_bundle_path"] = str(bundle_path)
            data = fold_data(bundle,task["animal"],task["fold"],core,config,training_only=task["role"] == "fit")
        common = dict(schema=SCHEMA,status="completed",signature=signature,science_signature=science_signature,task=task,
            config=config,
            animal=task["animal"],model=task["model"],fold=int(task["fold"]),
            scaling=data["scaling"],runtime=runtime_info,
            heldout_groups=data["fold"]["heldout"],
            bundle_id=raw_manifest.get("bundle_id"),source_hashes=design.get("source_hashes",{}),
            completed_at=utcnow(),fit_type="cross_validated")
        if task["role"] == "fit":
            baseline_path = task_directory(run,dict(role="fixed",animal=task["animal"],
                model="no_learning",fold=task["fold"]))/"result.json"
            baseline = read_json(baseline_path)
            if baseline.get("status") != "completed" or baseline.get("science_signature") != science_signature:
                raise ValueError("Matching no-learning training baseline is not complete")
            result = fit_start(data,task["model"],task["start"],config,core,output,monitor,
                signature,initial_theta=baseline["theta"])
            result.update(common,start=int(task["start"]))
            if bool(task.get("preflight",False)):
                with monitor.phase("preflight_snapshot_probe"):
                    from vl2_snapshots import export_trial_checkpoints
                    probe_id = str(data["frame"].iloc[0].session_id)
                    probe_bundle = load_bundle(bundle_path,session_ids=[probe_id],verify=True,
                        load_histories=True,load_sessions=True)
                    import vlfitting_learners as learners
                    history = probe_bundle["prepared"]["histories"][0]
                    raw_values = core.replay_history(task["model"],result["parameters"],history,
                        engine=probe_bundle["prepared"]["engine"])
                    result["preflight_snapshot_probe"] = export_trial_checkpoints(history,task["model"],
                        result["parameters"],output/"snapshot_probe",session=probe_bundle["sessions"][0],
                        expected_values=raw_values,provenance=dict(fit_type="training_probe_not_out_of_fold",
                            animal=task["animal"],fold=int(task["fold"]),signature=signature),
                        persistence_sec=float(config["sg_persistence_sec"]))
        elif task["role"] == "fixed":
            model = task["model"]
            if model not in FIXED:
                raise ValueError("Fixed task must be no_learning or ideal_observer")
            values = bundle["no_learning_values"] if model == "no_learning" else bundle["ideal_values"]
            with monitor.phase("fixed_readout"):
                fitted = core.fit_readout(data["arrays"],values,data["fit_weight"],
                    no_value=model == "no_learning",maxiter=config["maxiter"],readout_backend="jax",
                    likelihood=config["likelihood"],l2=config["l2"])
            result = dict(**common,parameters={"alpha":0.} if model == "no_learning" else {},
                theta=np.asarray(fitted["theta"]).tolist(),training_objective=float(fitted["objective"]),
                training_nll=float(core.likelihoods.transition_nll(core.transition_rates(fitted["theta"],data["arrays"],values),
                    data["arrays"]["xi"],data["arrays"]["duration"],weight=data["fit_weight"],likelihood=config["likelihood"])),
                optimizer_success=bool(fitted["success"]),optimizer_message=str(fitted["message"]),
                readout_projected_gradient_max=fitted["readout_projected_gradient_max"],
                learner_optimizer_success=True,joint_gradient_converged=fitted["readout_projected_gradient_max"]<config["readout_gradient_tolerance"],
                learner_cycles=0,convergence=[],review_flags=[])
            result = _save_score(run,task,result,bundle,data,core,monitor,config)
        elif task["role"] == "score":
            records = []
            for start in range(1,int(config["n_starts"])+1):
                path = task_directory(run,dict(task,role="fit",start=start))/"result.json"
                if not path.exists():
                    raise ValueError(f"Missing start {start}; winner selection is not yet valid")
                record = read_json(path)
                expected = digest(dict(common=science_signature,model=task["model"],role="fit",start=start))
                if record.get("signature") != expected:
                    raise ValueError(f"Start {start} belongs to a different scientific configuration")
                records.append(record)
            winner = choose_start(records,config["n_starts"])
            result = dict(winner)
            result.update(common)
            result["start"] = winner["start"]
            result["start_comparison"] = [dict(start=r["start"],training_objective=r["training_objective"],
                parameters=r["parameters"],review_flags=r.get("review_flags",[])) for r in records]
            result = _save_score(run,task,result,bundle,data,core,monitor,config)
        else:
            raise ValueError("Unknown role")
        result["resource"] = monitor.summary()
        atomic_json(result_path,result)
        monitor.event("completed",result=str(result_path),training_objective=result["training_objective"])
        return result
    except BaseException as error:
        failure = dict(schema=SCHEMA,status="interrupted" if isinstance(error,(InterruptedError,KeyboardInterrupt)) else "failed",signature=signature,task=task,
            error=f"{type(error).__name__}: {error}",traceback=traceback.format_exc(),resource=monitor.summary())
        atomic_json(output/"failure.json",failure)
        atomic_json(result_path,failure)
        monitor.event("failed",error=failure["error"])
        raise
    finally:
        for number,handler in previous_handlers.items(): signal.signal(number,handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True)
    parser.add_argument("--task-id",required=True)
    parser.add_argument("--device",choices=("cpu","gpu"))
    args = parser.parse_args(argv)
    run_task(args.run,args.task_id,device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
