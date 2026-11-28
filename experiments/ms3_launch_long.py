"""Run the frozen MS3 protocol for the controller-confirmed allocation duration.

Scheduling only: does not modify the experiment runner, RNG, tasks or result format.
"""
import argparse, gc, json, os, runpy, subprocess, sys, time
from pathlib import Path
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/"experiments"))

def duration(value):
    if value in ("UNLIMITED","NOT_SET","N/A"):raise ValueError(value)
    days=0
    if "-" in value:
        day,value=value.split("-",1);days=int(day)
    parts=[int(x) for x in value.split(":")]
    if len(parts)==3:hours,minutes,seconds=parts
    elif len(parts)==2:hours=0;minutes,seconds=parts
    elif len(parts)==1:hours=0;minutes=parts[0];seconds=0
    else:raise ValueError(value)
    return days*86400+hours*3600+minutes*60+seconds

def budget(fields):
    # The frozen worker separately reserves ~4 minutes; this adds six minutes
    # of safety so the final fit has up to ~10 minutes to finish.
    return max(0,duration(fields["TimeLimit"])-duration(fields["RunTime"])-360)

def self_test():
    import importlib.util
    assert Path(importlib.util.find_spec("ms2_run").origin)==REPO/"experiments/ms2_run.py"
    assert duration("1-02:03:04")==93784
    assert duration("12:00:00")==43200
    assert budget(dict(TimeLimit="02:00:00",RunTime="00:10:00"))==6240
    assert budget(dict(TimeLimit="12:00:00",RunTime="00:02:00"))==42720
    # A stale 15-minute projected end cannot shorten the confirmed 12-hour budget.
    old=os.environ.get("SLURM_JOB_END_TIME")
    try:
        os.environ["SLURM_JOB_END_TIME"]=str(int(time.time()+900))
        assert budget(dict(TimeLimit="12:00:00",RunTime="00:02:00"))==42720
    finally:
        if old is None:os.environ.pop("SLURM_JOB_END_TIME",None)
        else:os.environ["SLURM_JOB_END_TIME"]=old
    print("LONG_WORKER_DEADLINE_REGRESSION_PASSED",flush=True)

def controller(job):
    for attempt in range(3):
        try:
            text=subprocess.check_output(["scontrol","show","job",job,"-o"],text=True,timeout=15)
            fields=dict(word.split("=",1) for word in text.split() if "=" in word)
            if "TimeLimit" in fields and "RunTime" in fields:return fields
        except (subprocess.SubprocessError,ValueError) as exc:
            print(json.dumps(dict(stage="controller_retry",attempt=attempt,error=str(exc))),flush=True)
        time.sleep(1)
    # The new sbatch template requests a fixed 12h, with no time-min shortening.
    start=float(os.environ.get("SLURM_JOB_START_TIME",time.time()))
    elapsed=max(0,int(time.time()-start))
    h,rest=divmod(elapsed,3600);m,s=divmod(rest,60)
    return dict(TimeLimit="12:00:00",RunTime=f"{h:02d}:{m:02d}:{s:02d}",
                fallback="fixed requested limit minus actual start elapsed")

def cancel_pending_siblings():
    array=os.environ.get("SLURM_ARRAY_JOB_ID")
    if array:
        subprocess.run(["scancel","--state=PENDING",array],check=False)

def main():
    p=argparse.ArgumentParser();p.add_argument("--self-test",action="store_true")
    p.add_argument("--out",default="results/ms3/reproduction")
    a=p.parse_args()
    if a.self_test:self_test();return
    os.chdir(REPO)
    job=os.environ["SLURM_JOB_ID"]
    original_end=os.environ.pop("SLURM_JOB_END_TIME",None)
    # Do not let the frozen worker use a stale projected end-time environment value.
    from ms3_suite import manifest as make_manifest
    manifest=make_manifest()
    output=Path(a.out).resolve()
    out=output/"runs"
    remaining=lambda:sum(not (out/(t["id"]+".json")).exists() for t in manifest)
    for session in range(3):
        n_before=remaining()
        if not n_before:
            print("ALL_CORE_TASKS_COMPLETE",flush=True);cancel_pending_siblings();return
        fields=controller(job);seconds=budget(fields)
        print(json.dumps(dict(stage="allocation_budget",job_id=job,session=session,
             controller_limit=fields["TimeLimit"],controller_runtime=fields["RunTime"],
             controller_end=fields.get("EndTime"),ignored_projected_end_env=original_end,
             worker_budget_seconds=seconds,remaining_fits=n_before)),flush=True)
        if seconds<600:return
        started=time.monotonic()
        sys.argv=[str(REPO/"experiments/ms3_suite.py"),"--seconds",str(seconds),"--out",str(output)]
        runpy.run_path(sys.argv[0],run_name="__main__")
        gc.collect()
        n_after=remaining()
        elapsed=time.monotonic()-started
        print(json.dumps(dict(stage="worker_session_finished",session=session,
             elapsed_seconds=round(elapsed),remaining_fits=n_after)),flush=True)
        if n_after==0:
            cancel_pending_siblings();return
        if elapsed>seconds-600:return
        # An early yield can occur if every unfinished fit is held by another
        # worker. Briefly retry inside this allocation instead of rejoining a queue.
        if session<2:time.sleep(30)
if __name__=="__main__":main()
