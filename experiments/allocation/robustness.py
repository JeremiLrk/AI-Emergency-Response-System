"""Controlled seed, workload and feature experiments with frozen confirmation."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
from tempfile import mkdtemp, NamedTemporaryFile
from time import perf_counter

from emergency_response.learning.allocation.learner import AllocationQ
from emergency_response.learning.allocation.policy import action_features
from emergency_response.project_paths import PART2_GENERATED, PROJECT_ROOT, portable_path
from experiments.late_admission.common import DaySpec, digest, ensure_dataset, ensure_recorded_datasets, read_json, save_csv, save_json

from . import final_study as final
from .generalization import ROOT as PREVIOUS, Decisions, WORKLOADS, historical_seeds
from .generalization_reports import summarize
from .study import OUTPUT, describe, fit, run_day

ROOT = OUTPUT/"robustness"
NEW = (4013, 4019, 4021, 4027)
MIXED = (4051, 4057, 4073, 4079)
CONFIRM = (4091, 4093, 4099, 4111)
CHECKPOINTS = (12,24,48,96)
ORIGINAL = "learned-shared-common-12"
REFERENCE = "original-rl"
BASES = ("strict", "scarce", "spatial", REFERENCE)
RULE = ("Prefer models meeting the strict Critical/High/total and 105% overtime limits at more workloads. "
        "Then prefer more workloads meeting Critical/High/total and reward versus original RL. "
        "Then maximize worst heavy-workload Critical rate change versus original RL, followed by mean Critical "
        "and High rate changes versus original RL. Stable ties favor original RL, then archive order.")


def specs(rows):
    return [DaySpec(PROJECT_ROOT/r["path"], r["seed"], r["split"], r["day"], r.get("workload",1.), r["fingerprint"])
            for r in rows]


def with_load(days):
    return [{**r,"workload": d.scale} for r,d in zip(describe(days), days, strict=True)]


def dataset(root, seed, count, scale=1., split="training"):
    return ensure_dataset(PART2_GENERATED/"AllocationRobustness"/f"seed-{seed}"/f"load-{scale:.2f}-{split}",
                          seed, {split:count}, scale, root/"logs"/f"seed-{seed}"/f"load-{scale:.2f}-{split}")


def mixed_order(groups):
    """Cycle workloads each four days and rotate their assignment across seed blocks."""
    return [groups[(seed, WORKLOADS[(i+seed)%4])][i] for seed in range(4) for i in range(24)]


def original_inputs(root):
    manifest = read_json(final.ROOT/"details"/"inputs.json")
    archived = specs(manifest["training"])
    paths = tuple(d.path for d in specs(manifest["fitting"]))
    if describe(final.inputs(root, final.TRAIN_SEEDS, "training")) != manifest["training"]:
        raise ValueError("Original training sequence changed")
    old = read_json(PREVIOUS/"frozen.json")
    model_path = final.ROOT/"models"/f"{ORIGINAL}.json"
    if digest(model_path.read_bytes()) != old["sha256"] or old["policy"] != ORIGINAL:
        raise ValueError("Original checkpoint changed")
    refs = {tag: final.read_config(final.ROOT, tag) for tag in BASES[:3]}
    refs[REFERENCE] = (REFERENCE, *final.read_config(final.ROOT, ORIGINAL)[1:])
    for n in CHECKPOINTS:
        name = f"learned-shared-common-{n}"
        info = read_json(final.ROOT/"models"/f"{name}.json")
        if (info["trained_days"] != manifest["training"][:n] or info["fitting_paths"] != [portable_path(p) for p in paths]
                or info["learner_seed"] != 31 or info["training_variant"] != "common" or info["planned_days"] != 96
                or info["epsilon"] != [.3,.1] or info["training_round"] != 1
                or info["common_reward"] != old["model"]["common_reward"]
                or info["response_cap_seconds"] != 60
                or abs(info["last_epsilon"]-(.30-.20*(n-1)/95)) > 1e-12):
            raise ValueError("Incompatible archived control")
        final.read_config(final.ROOT,name)
    return archived, paths, refs, old


def train_task(task):
    root, family, seed, days, paths, mode = task
    name = f"{family}-s{seed}"
    start=perf_counter()
    configs=final.training(root, days, paths, name, CHECKPOINTS,96,seed=seed,mode=mode,record_workload=True)
    save_json(root/"details"/f"{name}-runtime.json", {"seconds":perf_counter()-start})
    return configs


class RankingTrace(Decisions):
    record_vectors = False

    def __init__(self, forecast, model):
        super().__init__(forecast)
        self.model = model

    def __call__(self, snapshot, chosen, options, scores, substitutions):
        super().__call__(snapshot, chosen, options, scores, substitutions)
        metrics = {a:scores.measure(batch,spatial=True) for a,batch in options.items()}
        vectors = action_features(snapshot,metrics,scores.providers,shared=True,workload_aware=True)
        row = self.rows[-1]
        row.update(vectors=vectors if self.record_vectors else None,
                   q_values={a:self.model.value(v[:len(self.model.weights)]) for a,v in vectors.items()},
                   pending_incidents=sum(v.status=="pending" for v in snapshot.incidents),
                   recent_urgent=sum(snapshot.time-600<v.incident.timestamp<=snapshot.time
                                     and v.incident.priority in ("High","Critical") for v in snapshot.incidents),
                   response_extra=metrics[chosen][0]-metrics["strict"][0])


def evaluate_task(task):
    day, paths, configs = task
    rows=[]
    for name, mode, weights, critical, cap in configs:
        model = AllocationQ(weights, shared=True, workload_aware=mode=="workload-learned") if weights is not None else None
        trace = RankingTrace(fit(paths)[1],model) if model else None
        if trace is not None:
            trace.record_vectors = name == "learned-shared-common-24"
        row = run_day(day,paths,mode,learner=model,critical=critical,cap=cap,observe=trace)
        if model and model.weights != tuple(weights):
            raise ValueError("Frozen weights changed")
        row.update(policy=name,workload=day.scale,cohort="robustness")
        if trace:
            row["trace"]=trace.rows
        row.pop("trajectory_outcomes",None)
        rows.append(row)
    return rows


def evaluation(pool, days, paths, configs):
    # Chunk by scenario and model group so large checkpoint sets use all workers.
    tasks=[(d,paths,configs[i:i+4]) for d in days for i in range(0,len(configs),4)]
    rows=[]
    for i, group in enumerate(pool.map(evaluate_task,tasks),1):
        rows.extend(group)
        if i%64==0:
            print(f"Evaluated {i}/{len(tasks)} scenario/configuration groups",flush=True)
    return rows


def grouped(rows, by_seed=False):
    groups=defaultdict(list)
    for r in rows:
        groups[r["workload"],"all"].append(r)
        if by_seed:
            groups[r["workload"],r["seed"]].append(r)
    return [r for (w,seed),g in groups.items() for r in summarize(g,seed,"robustness",w)]


def selection(rows):
    table={(r["policy"],r["workload"]):r for r in grouped(rows)}
    ref={w:table[REFERENCE,w] for w in WORKLOADS}
    checks=("critical_on_time","high_on_time","on_time","reward")
    ordered=list(dict.fromkeys(r["policy"] for r in rows))
    def score(p):
        values=[table[p,w] for w in WORKLOADS]
        crit=[r["critical_rate"]-ref[w]["critical_rate"] for w,r in zip(WORKLOADS,values)]
        high=[r["high_rate"]-ref[w]["high_rate"] for w,r in zip(WORKLOADS,values)]
        return (sum(r["eligible"] for r in values),
                sum(all(r[k]>=ref[w][k] for k in checks) for w,r in zip(WORKLOADS,values)),
                min(crit[2:]),mean(crit),mean(high),p==REFERENCE)
    challengers=[p for p in ordered if p not in BASES]
    return max([REFERENCE,*challengers],key=score),max(challengers,key=score), {p:score(p) for p in [REFERENCE,*challengers]}


def save_raw(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        work = Path(file.name)
    try:
        with gzip.open(work,"wt",encoding="utf-8") as file:
            json.dump(rows,file,separators=(",",":"),allow_nan=False)
        work.replace(path)
    finally:
        work.unlink(missing_ok=True)


def historical_pool(logs=ROOT / "logs" / "prerequisites"):
    manifest = read_json(PREVIOUS / "inputs.json")
    records = [{**day, "workload": entry["workload"]} for entry in manifest
               if entry["cohort"] != "held-out" for day in entry["days"]]
    ensure_recorded_datasets(records, logs)
    with gzip.open(PREVIOUS/"trajectories.json.gz","rt",encoding="utf-8") as f:
        rows=json.load(f)
    wanted=[r for r in rows if r["cohort"]!="held-out" and r["day"]<2]
    base=[]
    for r in wanted:
        row={k:v for k,v in r.items() if k!="trajectory_outcomes"}
        row.update(policy=REFERENCE if r["policy"]==ORIGINAL else r["policy"],cohort="robustness")
        base.append(row)
    strict=[r for r in base if r["policy"]=="strict"]
    ds=specs([{"path":r["scenario"],**r} for r in strict])
    if not {(d.path.relative_to(PROJECT_ROOT).as_posix(), d.seed, d.index, d.split, d.scale, d.input_signature)
            for d in ds} <= {(r["path"], r["seed"], r["day"], r["split"], r["workload"], r["fingerprint"])
                             for r in records}:
        raise ValueError("Archived development evidence differs from the verified input manifest")
    return ds,base


def training_plan(root, archived, paths):
    varied=[d for seed in NEW for d in dataset(root,seed,24)]
    groups={(i,w):dataset(root,seed,24,w) for i,seed in enumerate(MIXED) for w in WORKLOADS}
    match=[d for i in range(4) for d in groups[i,1.]]
    mix=mixed_order(groups)
    return [(root,f,s,days,paths,m) for f,seeds,days,m in (
        ("original",(57,83),archived,"learned"),("new",(31,),varied,"learned"),
        ("matched",(31,),match,"learned"),("mixed",(31,57,83),mix,"learned"),
        ("aware",(31,57,83),mix,"workload-learned")) for s in seeds]


def freeze_new_challengers(root):
    selected=read_json(root/"selected.json")
    scores=selected["scores"]
    new=[p for p in scores if (root/"models"/f"{p}.json").exists()]
    strongest=max(new,key=scores.__getitem__)
    aware=max((p for p in new if "-aware-" in p),key=scores.__getitem__)
    names=list(dict.fromkeys([strongest,aware]))
    result={name:digest((root/"models"/f"{name}.json").read_bytes()) for name in names}
    save_json(root/"frozen-new-challengers.json",{"checkpoints":result,"rule":
              "Best newly trained and best workload-aware challenger by the same frozen development rule."})
    return names


def confirm_new_challengers(root,workers):
    names=freeze_new_challengers(root)
    _, paths, _, _=original_inputs(root)
    confirmation=specs(read_json(root/"confirmation-inputs.json"))
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        rows=evaluation(pool,confirmation,paths,[final.read_config(root,name) for name in names])
    save_raw(root/"details"/"new-challengers.json.gz",rows)


def study(root,workers):
    archived,paths,refs,old=original_inputs(root)
    development,base=historical_pool(root / "logs" / "prerequisites")
    frozen_path=root/"protocol.json"
    protocol = {"reference":old,"new_seeds":NEW,"mixed_seeds":MIXED,"confirmation_seeds":CONFIRM,
                "selection_rule":RULE,"learner_seeds":[31,57,83],"development":with_load(development)}
    if frozen_path.exists():
        if read_json(frozen_path) != json.loads(json.dumps(protocol)):
            raise ValueError("Existing robustness protocol changed")
    else:
        if set((*NEW,*MIXED,*CONFIRM)) & historical_seeds():
            raise ValueError("New seed overlaps historical metadata")
        save_json(frozen_path,protocol)
    tasks=training_plan(root,archived,paths)
    for _,_,_,days,_,_ in tasks:
        final.verify_disjoint(days,development)
    save_json(root/"training-inputs.json",{family:with_load(days) for _,family,_,days,_,_ in tasks})
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        variants=[c for group in pool.map(train_task,tasks) for c in group]
        controls=[final.read_config(final.ROOT,f"learned-shared-common-{n}") for n in CHECKPOINTS[1:]]
        rows=base+evaluation(pool,development,paths,controls+variants)
        by_model={p:{r["fingerprint"]:(r["critical_on_time"],r["high_on_time"],r["on_time"])
                    for r in rows if r["policy"]==p} for p in ("learned-shared-new-s31-96","learned-shared-common-96")}
        sample,control=by_model.values()
        changed=sum(sample[k]!=control[k] for k in sample)
        save_json(root/"dataset-sensitivity.json",{"different_operational_days":changed,
                  "comparison_days":len(sample),"additional_seed_trigger_days":8})
        if changed>=8:
            new_days=next(d for _,f,_,d,_,_ in tasks if f=="new")
            extras=[(root,"new",s,new_days,paths,"learned") for s in (57,83)]
            more=[c for group in pool.map(train_task,extras) for c in group]
            variants.extend(more)
            rows.extend(evaluation(pool,development,paths,more))
        save_raw(root/"details"/"development.json.gz",rows)
        choice,best,scores=selection(rows)
        print(f"Decision from development: {choice}; strongest new checkpoint: {best}",flush=True)
        finalist=next(c for c in variants+controls if c[0]==best)
        path=(final.ROOT if best in {c[0] for c in controls} else root)/"models"/f"{best}.json"
        save_json(root/"selected.json",{"selected":choice,"finalist":best,"checkpoint":portable_path(path),
                 "checksum":digest(path.read_bytes()),"scores":scores,"rule":RULE})
        new_challengers = freeze_new_challengers(root)
        confirmation=[d for w in WORKLOADS for seed in CONFIRM
                      for d in dataset(root,seed,16 if w==1 else 4,w,"evaluation")]
        final.verify_disjoint(archived,development,confirmation)
        for _,_,_,days,_,_ in tasks:
            final.verify_disjoint(days,confirmation)
        save_json(root/"confirmation-inputs.json",with_load(confirmation))
        confirmed=evaluation(pool,confirmation,paths,[*refs.values(),finalist])
        save_raw(root/"details"/"confirmation.json.gz",confirmed)
        extra=evaluation(pool,confirmation,paths,[final.read_config(root,name) for name in new_challengers
                                                if name!=best])
        save_raw(root/"details"/"new-challengers.json.gz",extra)
    if digest((PROJECT_ROOT/old["checkpoint"]).read_bytes())!=old["sha256"]:
        raise ValueError("Original weights changed on disk")
    save_json(root/"runtime.json",{"workers":workers,"wall_seconds":perf_counter()-start})
    from .robustness_diagnostics import run as diagnose
    diagnose(root,min(workers,4))
    from .robustness_reports import reports
    reports(root)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number",choices=["allocation-robustness"])
    parser.add_argument("--workers",type=int,default=10)
    parser.add_argument("--reproduce",action="store_true")
    parser.add_argument("--reports-only",action="store_true")
    parser.add_argument("--verify-prerequisites", action="store_true",
                        help="Restore and fingerprint-check archived inputs without training or evaluating")
    parser.add_argument("--confirm-new",action="store_true",help=argparse.SUPPRESS)
    a=parser.parse_args()
    if a.workers<1:
        parser.error("--workers must be positive")
    root=ROOT
    if a.verify_prerequisites:
        if a.reproduce or a.reports_only or a.confirm_new:
            parser.error("--verify-prerequisites runs by itself")
        archived, fitting, _, _ = original_inputs(root)
        development, baselines = historical_pool()
        final.verify_disjoint(archived, development)
        print(f"Verified {len(archived)} original training days, {len(fitting)} fitting paths, "
              f"{len(development)} development days and {len(baselines)} archived policy rows.")
        return
    if a.reproduce:
        parent=OUTPUT/"reproductions"
        parent.mkdir(parents=True,exist_ok=True)
        root=Path(mkdtemp(prefix="robustness-",dir=parent))
        if (ROOT/"protocol.json").exists():
            save_json(root/"protocol.json",read_json(ROOT/"protocol.json"))
    if a.confirm_new:
        confirm_new_challengers(root,a.workers)
    elif a.reports_only:
        from .robustness_reports import reports
        reports(root)
    elif (root/"selected.json").exists():
        parser.error("Completed outputs preserved. Pass --reproduce.")
    else:
        study(root,a.workers)


if __name__=="__main__":
    main()
