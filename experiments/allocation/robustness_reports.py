"""Aggregates, matched comparisons and compact figures for allocation robustness."""
from collections import defaultdict
from math import fsum
import re
import gzip
import json
from statistics import mean
import subprocess

from experiments.late_admission.common import read_json, save_csv, save_json

from .generalization_reports import METRICS, flatten, paired_aggregate, ratio
from .robustness import BASES, REFERENCE, WORKLOADS, grouped
from .final_study import ROOT as ARCHIVE

COMPARISONS=(*METRICS,"medium_on_time","low_on_time","medium_rate","low_rate")


def model_metadata(name):
    if name==REFERENCE:
        return {"learner_seed":31,"training_family":"original","checkpoint_days":12,"feature_version":"allocation-v2"}
    if name.startswith("learned-shared-"):
        seed=re.search(r"-s(\d+)-",name)
        return {"learner_seed":int(seed[1]) if seed else 31,
                "training_family":name.removeprefix("learned-shared-").partition("-")[0],
                "checkpoint_days":int(name.rsplit("-",1)[1]),
                "feature_version":"allocation-v3" if "-aware-" in name else "allocation-v2"}
    return {}



def read_rows(root, phase):
    with gzip.open(root/"details"/f"{phase}.json.gz","rt",encoding="utf-8") as file:
        return json.load(file)


def paired(rows):
    by_fingerprint=defaultdict(dict)
    for r in rows:
        by_fingerprint[r["fingerprint"]][r["policy"]]=flatten(r)
    for group in by_fingerprint.values():
        for name,row in group.items():
            for reference in BASES:
                if reference==name or name in BASES and name!=REFERENCE:
                    continue
                base=group[reference]
                yield {"policy":name,"cohort":"robustness","reference":reference,
                       **{k:row[k] for k in ("seed","day","fingerprint","workload")},
                       **{f"{k}_delta":row[k]-base[k] if None not in (row[k],base[k]) else None for k in COMPARISONS},
                       **{f"{k}_base":base[k] for k in COMPARISONS}}


def paired_summary(rows, summary):
    groups=defaultdict(list)
    for r in rows:
        for seed in ("all",r["seed"]):
            groups[r["policy"],r["workload"],r["reference"],seed].append(r)
    table={(r["policy"],r["workload"],r["seed"]):r for r in summary}
    for (name,workload,reference,seed),group in groups.items():
        for r in paired_aggregate(group,seed,metrics=COMPARISONS):
            if (m:=r["metric"]).endswith("_rate"):
                prev=table[reference,workload,seed][m]
                new=table[name,workload,seed][m]
                r.update(absolute_difference=new-prev,relative_difference_percent=ratio(new-prev,prev),
                         rate_aggregation="pooled percentage-point change; daily difference unweighted")
            yield {"policy":name,**r}


def decision_stats(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r["policy"],r["workload"]].extend(r.get("trace",[]))
    for (policy,w),trace in groups.items():
        cuts=(("all",0),("busy_fraction",.6),("last_provider_skills",3),("recent_urgent",4),
              ("pending_incidents",3),("response_extra",15))
        for field,cut in cuts:
            for above in ((True,) if field=="all" else (False,True)):
                data=trace if field=="all" else [t for t in trace if field in t and (t[field]>=cut)==above]
                if not data:
                    continue
                gaps=[v[t["chosen"]]-v["strict"] for t in data if (v:=t.get("q_values"))]
                yield {"policy":policy,"workload":w,"state":field,"threshold":cut,"at_or_above":above,
                       "decisions":len(data),"mean_substitutions":mean(t["substitutions"] for t in data),
                       "mean_chosen_minus_strict_q":mean(gaps) if gaps else None,
                       **{f"chosen_{a}":sum(t["chosen"]==a for t in data) for a in BASES[:3]},
                       **{f"matches_{a}":sum(t["options"][t["chosen"]]==t["options"][a] for t in data) for a in BASES[:3]}}


def training_rows(root, summaries):
    steps=(12,24,48,96)
    files=[*sorted((root/"details").glob("*-training.json")),ARCHIVE/"details/common-training.json"]
    table=defaultdict(list)
    for r in summaries:
        if r["seed"]=="all":
            table[r["policy"]].append(r)
    for path in files:
        history=read_json(path)
        key=path.name.removesuffix("-training.json")
        for n in steps:
            part=[r["learning"] for r in history[:n]]
            if len(part)<n:
                continue
            label=f"learned-shared-{key}-{n}"
            if label=="learned-shared-common-12":
                label=REFERENCE
            updates=sum(r["updates"] for r in part)
            diagnostic={"training_days":n,"epsilon":history[n-1]["epsilon"],"training_updates":updates,
                        "mean_abs_td":sum(r["mean_abs_td"]*r["updates"] for r in part)/max(1,updates),
                        "max_abs_td":max(r["max_abs_td"] for r in part),
                        "learner_seed":int(m[1]) if (m:=re.search(r"-s(\d+)$",key)) else 31,
                        "train_family":key.partition("-")[0]}
            for action in BASES[:3]:
                samples=[r.get("td_by_action",{}).get(action,(0,0.,0.)) for r in part]
                count=sum(k[0] for k in samples)
                diagnostic[f"{action}_mean_signed_td"]=sum(k[1] for k in samples)/count if count else None
            yield from ({**r,**diagnostic} for r in table[label])


def common_state_rankings(root, rows):
    checkpoints={REFERENCE:read_json(ARCHIVE/"models/learned-shared-common-12.json")["weights"]}
    for folder in (ARCHIVE,root):
        pattern="learned-shared-common-*.json" if folder==ARCHIVE else "*.json"
        for path in (folder/"models").glob(pattern):
            if path.stem!="learned-shared-common-12":
                checkpoints[path.stem]=read_json(path)["weights"]
    states=defaultdict(list)
    for row in rows:
        if row["policy"]=="learned-shared-common-24":
            states[row["workload"]].extend(t for t in row["trace"] if t.get("vectors"))
    for w,group in states.items():
        def ranking(weights,t):
            return sorted(t["vectors"], key=lambda a:fsum(x*y for x,y in zip(weights,t["vectors"][a])),reverse=True)
        reference=[ranking(checkpoints[REFERENCE],t) for t in group]
        for name,weights in checkpoints.items():
            decisions=[ranking(weights,t) for t in group]
            yield {"workload":w,"policy":name,"states":len(group),
                   "different_ranking":sum(a!=b for a,b in zip(decisions,reference,strict=True)),
                   "different_batch":sum(t["options"][a[0]]!=t["options"][b[0]]
                                         for a,b,t in zip(decisions,reference,group,strict=True))}


def recommendation(root,summaries,record):
    table={(r["policy"],r["workload"]):r for r in summaries if r["seed"]=="all"}
    candidate=record["finalist"]
    heavy=all(table[candidate,w]["critical_on_time"]>=table[REFERENCE,w]["critical_on_time"] for w in (1.25,1.5))
    normal=table[candidate,1.]
    baseline=table[REFERENCE,1.]
    retention=normal["eligible"] and all(normal[k]>=baseline[k] for k in (
        "critical_on_time","high_on_time","on_time","reward"))
    eligible=sum(table[candidate,w]["eligible"] for w in WORKLOADS)
    reference_eligible=sum(table[REFERENCE,w]["eligible"] for w in WORKLOADS)
    promote=record["selected"]==candidate and heavy and retention and eligible>=reference_eligible
    save_json(root/"recommendation.json",{"learned_reference":candidate if promote else REFERENCE,
              "finalist":candidate,"promote":promote,"heavy_critical_retained":heavy,
              "normal_reference_outcomes_retained_and_eligible":retention,"eligible_workloads":eligible,
              "reference_eligible_workloads":reference_eligible})

def plot(root, summaries, finalist):
    out=root/"figures"
    out.mkdir(exist_ok=True)
    table={(r["policy"],r["workload"]):r for r in summaries if r["seed"]=="all"}
    labels={"scarce":"Fixed scarcity","spatial":"Fixed spatial scarcity",REFERENCE:"Original RL",finalist:"Frozen finalist"}
    for policy in dict.fromkeys(p for p,_ in table if p not in (*BASES,finalist)):
        info=model_metadata(policy)
        labels[policy]=f"{info['training_family'].title()} seed {info['learner_seed']}"
    for field,name,y in (("critical_rate","critical-by-workload.svg","Critical rate change (percentage points)"),
                         ("total_rate","total-by-workload.svg","Total rate change (percentage points)"),
                         ("overtime_seconds","overtime-by-workload.svg","Overtime change (%)")):
        path=out/name
        lines=['set terminal svg size 820,420 dynamic font "sans,11"',f'set output "{path}"',
               'set xlabel "Demand multiplier"',f'set ylabel "{y} vs strict CSP"','set grid ytics',
               'set key outside bottom horizontal']
        series=[]
        for i,(p,title) in enumerate(labels.items()):
            lines.append(f"$s{i} << EOD")
            for w in WORKLOADS:
                base=table["strict",w][field]
                delta=table[p,w][field]-base
                lines.append(f"{w} {delta if field.endswith('_rate') else 100*delta/base}")
            lines.append("EOD")
            series.append(f'$s{i} using 1:2 with linespoints linewidth 2 title "{title}"')
        lines.append("plot "+", ".join(series))
        subprocess.run(["gnuplot"],input="\n".join(lines)+"\n",text=True,check=True)


def plot_curve(root, rows):
    reference=next(r for r in rows if r["policy"]=="strict" and r["seed"]=="all" and r["workload"]==1.)
    table={r["policy"]:r["critical_rate"]-reference["critical_rate"]
           for r in rows if r["seed"]=="all" and r["workload"]==1.}
    destination=root/"figures"/"learning-curve.svg"
    lines=['set terminal svg size 820,420 dynamic font "sans,11"',f'set output "{destination}"',
           'set xlabel "Distinct training days"', 'set ylabel "Critical rate difference vs strict CSP (pp)"',
           'set grid ytics','set key outside bottom horizontal']
    series=[]
    for i,(label,prefix) in enumerate((("Original data","common"),("New normal data","new-s31"),
            ("Matched normal data","matched-s31"),("Mixed experience","mixed-s31"),("Workload-aware","aware-s31"))):
        lines.append(f"$s{i} << EOD")
        for day in (12,24,48,96):
            model=REFERENCE if prefix=="common" and day==12 else f"learned-shared-{prefix}-{day}"
            lines.append(f"{day} {table[model]}")
        lines.append("EOD")
        series.append(f'$s{i} using 1:2 with linespoints linewidth 2 title "{label}"')
    lines.append("plot "+", ".join(series))
    subprocess.run(["gnuplot"],input="\n".join(lines)+"\n",text=True,check=True)


def reports(root):
    data={phase:read_rows(root,phase) for phase in ("development","confirmation")}
    if (root/"details"/"new-challengers.json.gz").exists():
        data["confirmation"].extend(read_rows(root,"new-challengers"))
    summaries={phase:grouped(rows,by_seed=True) for phase,rows in data.items()}
    for phase,rows in data.items():
        by_fingerprint=defaultdict(list)
        for r in rows:
            by_fingerprint[r["fingerprint"]].append(r)
        for group in by_fingerprint.values():
            if (len({r["policy"] for r in group}) != len(group)
                    or len({tuple(r[k] for k in ("released","critical_released","high_released",
                                                  "medium_released","low_released")) for r in group}) != 1
                    or not all(r["validated"] for r in group)):
                raise ValueError(f"{phase} evaluation is inconsistent")
    save_csv(root/"summary.csv",[{"phase":p,**model_metadata(r["policy"]),**r}
                                for p,rows in summaries.items() for r in rows])
    save_csv(root/"learning-curve.csv",list(training_rows(root,summaries["development"])))
    details=root/"details"
    save_csv(details/"per-day.csv",[{"phase":p,**model_metadata(r["policy"]),**flatten(r)} for p,rows in data.items() for r in rows])
    differences={phase:list(paired(rows)) for phase,rows in data.items()}
    save_csv(details/"paired-per-day.csv",[{"phase":p,**r} for p,rows in differences.items() for r in rows])
    save_csv(details/"paired-summary.csv",[{"phase":p,**r} for p,rows in differences.items()
                                          for r in paired_summary(rows,summaries[p])])
    save_csv(details/"decisions.csv",[{"phase":p,**r} for p,rows in data.items() for r in decision_stats(rows)])
    save_csv(details/"common-state-rankings.csv",list(common_state_rankings(root,data["development"])))
    record=read_json(root/"selected.json")
    recommendation(root,summaries["confirmation"],record)
    plot(root,summaries["confirmation"],record["finalist"])
    plot_curve(root,summaries["development"])
    print(f"Main CSV: {root/'summary.csv'}",flush=True)
