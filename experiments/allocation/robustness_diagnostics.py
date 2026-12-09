"""Small observational and intervention replay on the earlier workload study."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from statistics import median

from emergency_response.learning.allocation.learner import AllocationQ
from emergency_response.learning.relocation.training import Day
from emergency_response.relocation import district
from experiments.late_admission.common import save_csv, save_json

from .robustness import RankingTrace, historical_pool, original_inputs, ROOT, REFERENCE, WORKLOADS
from .study import run_day, fit


class LifecycleTrace(RankingTrace):
    record_assignments = True

    def __call__(self,*args):
        super().__call__(*args)
        self.rows[-1]["forecast"] = list(map(float,self.forecast(args[0])))


def audit(task):
    day,paths,weights,intervene=task
    frozen=AllocationQ(weights,shared=True)
    trace=LifecycleTrace(fit(paths)[1],frozen)
    row=run_day(day,paths,"learned",learner=frozen,observe=trace)
    original={r["id"]:r for r in row["trajectory_outcomes"]}
    next_jobs=defaultdict(list)
    for job in row["trajectory_assignments"]:
        next_jobs[job["responder"]].append(job)
    source=Day.load(day.path)
    areas={n.id:district(n) for n in source.scenario.nodes}
    locations={i.id:i.location for i in source.scenario.incidents}
    output=[]
    forecasts=[]
    for t in trace.rows:
        start=t["time"]
        district_prediction=max(range(6),key=t["forecast"].__getitem__)
        future=[i for i in original.values()
                if i["priority"]=="Critical" and start<i["release"]<=start+1200]
        forecasts.append((sum(areas[locations[i["id"]]]==district_prediction for i in future),len(future)))
        base, selected=t["options"]["strict"],t["options"][t["chosen"]]
        for incident in base:
            old,new=base[incident],selected[incident]
            if old==new:
                continue
            for responder in set(old["responders"])-set(new["responders"]):
                first=next((x for x in next_jobs[responder] if x["departure"]>=start),None)
                next_critical=next((x for x in next_jobs[responder] if start<=x["departure"]<old["completion"]
                                    and original[x["id"]]["priority"]=="Critical"),None)
                output.append({"workload":day.scale,"seed":day.seed,"day":day.index,
                               "incident":incident,"time":start,"responder":responder,
                               "wait_seconds":first["departure"]-start if first else None,
                               "critical_before_counterfactual_completion":next_critical is not None,
                               "added_team_arrival_seconds":new["arrival"]-old["arrival"],
                               "added_responder_occupation_seconds":(new["completion"]-start)*len(new["responders"])
                               -(old["completion"]-start)*len(old["responders"]),
                               "next_job_changes_district":areas[first["origin"]]!=areas[first["destination"]]
                               if first else None})
    evidence=None
    if intervene and (point:=next((x for x in trace.rows if x["chosen"]!="strict"),None)):
        hits=[]
        def switch(snapshot,chosen,options,scores,substitutions):
            if snapshot.time==point["time"] and chosen==point["chosen"] and not hits:
                hits.append(snapshot.time)
                return "strict"
        branch=run_day(day,paths,"learned",learner=frozen,observe=switch)
        if len(hits)!=1:
            raise ValueError("Intervention state failed to replay")
        evidence={"workload":day.scale,"seed":day.seed,"scenario":row["scenario"],"decision_time":point["time"],
                  **{f"frozen_minus_intervention_{k}":row[k]-branch[k]
                     for k in ("critical_on_time","high_on_time","on_time","reward","overtime_seconds")},
                  "validated":row["validated"] and branch["validated"]}
    if frozen.weights!=tuple(weights):
        raise ValueError("Diagnostic changed frozen weights")
    return output,forecasts,[t["substitutions"] for t in trace.rows],evidence


def run(root,workers=4):
    _,paths,refs,_=original_inputs(root)
    days,_=historical_pool()
    sample=[d for d in days if d.index==0]
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as workers:
        rows=list(workers.map(audit,[(d,paths,refs[REFERENCE][2],d.seed==min(x.seed for x in sample)) for d in sample]))
    summary=[]
    for w in WORKLOADS:
        indices=[i for i,d in enumerate(sample) if d.scale==w]
        items=[x for i in indices for x in rows[i][0]]
        hits=sum(h for i in indices for h,_ in rows[i][1])
        upcoming=sum(n for i in indices for _,n in rows[i][1])
        substitutions=[x for i in indices for x in rows[i][2]]
        waits=[r["wait_seconds"] for r in items if r["wait_seconds"] is not None]
        summary.append({"workload":w,"days":len(indices),"preserved_responder_slots":len(items),
                        "median_wait_to_next_assignment_seconds":median(waits) if waits else None,
                        "assigned_again":len(waits),
                        "critical_before_counterfactual_completion":sum(r["critical_before_counterfactual_completion"] for r in items),
                        "median_added_team_arrival_seconds":median(r["added_team_arrival_seconds"] for r in items),
                        "median_added_occupation_seconds":median(r["added_responder_occupation_seconds"] for r in items),
                        "next_job_changes_district":sum(r["next_job_changes_district"] is True for r in items),
                        "genuine_decisions":len(substitutions),
                        "median_candidate_substitutions":median(substitutions) if substitutions else None,
                        "top_district_critical_capture_percent":100*hits/upcoming if upcoming else None,
                        "overlapping_critical_releases_scored":upcoming})
    save_csv(root/"details"/"workload-mechanisms.csv",summary)
    save_csv(root/"details"/"preservation-waits.csv",[x for result in rows for x in result[0]])
    save_json(root/"details"/"interventions.json",[r[3] for r in rows if r[3]])
    print("Workload trajectory diagnostics complete",flush=True)


if __name__=="__main__":
    run(ROOT)
