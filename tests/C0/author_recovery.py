"""Write offline parent/dispatch exchanges and crash snapshots with synthetic prompt bytes."""
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path

from deephaul.core.canon import canon, request_canon, strict_loads
from deephaul.core.hashing import state_hash
from deephaul.core.wire import enrich_observation, public_reply
from deephaul.testing import stub_engine as engine, stub_probes as probes
from deephaul.testing.fixtures import tiny_world

DATA = Path("deephaul/testing/fixtures")
UTC = "2026-11-18T10:00:00Z"
ID = "e-00000001"
PARAMS = '{"episode_id":"e-00000001","i":1.0,"action":{"type":"unknown","v":1e309,"near":1.0000000000000001}}'


def digest(data):
    return sha256(data).hexdigest()


def exchange(method, params, *, result=None, error=None):
    return dict(method=method, params=params, **({"result":result} if error is None else {"error":error}))


def make():
    state = engine.initial_state(tiny_world("stub"),engine.make_config(profile="tiny-stub"))
    params = strict_loads(PARAMS)
    invalid, reply = engine.step(state, None)
    bad_result = dict(reply=reply, observation=enrich_observation(engine.observe(invalid), reply), done=False, outcome="running")
    bad_params = dict(code=-32602, message="bad params")
    aborted = dict(code=-32004,message="episode aborted")
    ok = dict(ok=True)
    # Preserve the original numeric spellings in the raw requests, including a reordered identical retry.
    overflow = dict(request=PARAMS,retry='{"i":1,"action":{"near":1.0000000000000001,"v":10e308,"type":"unknown"},"episode_id":"e-00000001"}',
        conflict=PARAMS.replace("1.0000000000000001","1"),sha="91f14c7e67609559459588b9d3b486cb4e4f1e9161ddb6eb4ae61381ae3f974b",
        raw='{"action":{"near":1.0000000000000001,"type":"unknown","v":1'+"0"*309+"}}",
        result=bad_result,error=bad_params)
    history = []
    for i in range(1,21):
        state, reply = engine.step(state,dict(type="move_to",x=2,y=0))
        history.append(public_reply(reply))
    obs = enrich_observation(engine.observe(state),history[-1])
    payload = probes.build_payload(probes.choose_seq(obs))
    prior, expert = probes.forecasts(obs,payload)
    forecasts = dict(prior_forecast=prior,expert_forecast=expert)
    truth = engine.probe_truth(state,payload["seq"])
    raw = '{"p_hazard":0.2,"hold_value":"unknown","extra":true}'
    answers = probes.parse_answer(raw)
    system, user = b"Fixture system", b"Fixture probe 20"
    blobs = {digest(data):data.decode() for data in (system,user,b"accepted diagnostic")}
    reserve = dict(rec="reserve",invocation_id=1,reserved_utc=UTC,reservation="probe",purpose="probe",
                   vendor="fixture",account="acct1",job_id="probe-job",seed_ref="fixture:stub",
                   i=20,attempt=1,system_sha=digest(system),user_sha=digest(user))
    attempt = dict(invocation_id=1,attempt=1,started_utc=UTC,model_reported="example",user_sha=digest(user),
                   outcome="ok",error=None,exit_code=0,stdout_sha=digest(raw.encode()),tokens=None,
                   latency_ms=15,reservation="probe")
    finish = dict(rec="finish",invocation_id=1,attempt=attempt,system_bytes=len(system),user_bytes=len(user),
                  delivered_system_sha=digest(system),delivered_user_sha=digest(user),evidence_sha=digest(b"accepted diagnostic"))
    interrupted = dict(attempt,outcome="interrupted",error="interrupted",**dict.fromkeys(
        ("started_utc","model_reported","exit_code","stdout_sha","tokens","latency_ms")))
    unknown_finish = dict(finish,attempt=interrupted,**dict.fromkeys(
        ("system_bytes","user_bytes","delivered_system_sha","delivered_user_sha","evidence_sha")))
    accepted = dict(method="probe.answer",params=dict(raw=raw,tokens=None))
    record = dict(i=20,tick=state.tick,seq=payload["seq"],payload=payload,user_sha=digest(user),raw=raw,
                  answers=answers,truth=truth,scores=probes.score(answers,truth),tokens=None,attempts=[attempt],**forecasts)
    pending = dict(job_id=reserve["job_id"],episode_id=ID,kind="probe",i=20,system_sha=digest(system),user_sha=digest(user),
                   notes="keep the route",invocation_ids=[1],active_ms=15,active_since=None,paused_until=None,
                   accepted=accepted,forecasts=forecasts,pending_probe=record)
    before = dict(pending,invocation_ids=[],accepted=None,pending_probe=None,active_ms=0,active_since=UTC)
    deliver = dict(episode_id=ID,record=record)
    resume = dict(run_id="kt1",episode_id=ID)
    cursor = dict(episode_id=ID,observation=obs,calls=20,done=False,notes=pending["notes"],history=history[-12:],last_probe_i=20)
    probe_ack = exchange("harness.log_probe",deliver,result=ok)
    missing = dict(record,raw=None,answers=None,attempts=[],scores=probes.score(None,truth))
    abort_params = dict(episode_id=ID,reason="harness_error",detail="action reservation denied",attempts=[])
    terminal, final_reply = engine.step(state,dict(type="end_run"))
    act_params = dict(episode_id=ID,i=21,action=dict(type="end_run"))
    done = dict(reply=final_reply,observation=enrich_observation(engine.observe(terminal),final_reply),done=True,outcome=terminal.outcome)
    _, over = engine.step(terminal,None)
    terminal_exchanges = [exchange("play.act",act_params,result=done),exchange("play.act",act_params,result=done),
        exchange("play.act",dict(act_params,i=22),result=dict(done,reply=over)),
        exchange("episode.finalize",dict(episode_id=ID),result=dict(outcome="abandoned",haul=0,ticks=terminal.tick,
                 calls=21,max_depth=terminal.max_depth,log="fixture.jsonl",final_hash="b"*64))]
    lost_probe = [exchange("episode.resume",resume,result=dict(cursor,last_probe_i=None)),probe_ack,
                  exchange("episode.resume",resume,result=cursor),probe_ack,
                  exchange("harness.log_probe",dict(deliver,record=dict(record,raw="{}")),error=bad_params)]
    denied = [exchange("harness.log_probe",dict(deliver,record=missing),result=ok),
              exchange("harness.abort",abort_params,result=ok),exchange("harness.abort",abort_params,result=ok),
              exchange("episode.resume",resume,error=aborted),exchange("episode.finalize",dict(episode_id=ID),error=aborted),
              exchange("play.act",act_params,error=aborted)]
    controller_raw = request_canon(strict_loads(raw)).decode()
    controller = dict(i=20,seq=payload["seq"],**forecasts,answer_ready=True,answer_raw=controller_raw,
                      record=dict(record,user_sha=None,raw=controller_raw,attempts=[]))
    spool = dict(finish=finish,accepted=accepted)
    interrupted = dict(interrupted,reservation="action")
    unknown_finish = dict(unknown_finish,attempt=interrupted)
    interrupted_abort = dict(abort_params,attempts=[interrupted],detail="attempt limit after interruption")
    scenarios = [
        dict(at="reserve",journal=[dict(reserve,purpose="step",reservation="action",i=21)],
             pending=dict(before,kind="step",i=21,forecasts=None),spool=None,expected_finish=unknown_finish,
             linked_to="attempt_final",link=interrupted_abort),
        dict(at="spool",journal=[reserve],pending=before,spool=spool,expected_finish=finish,linked_to="probe",link=deliver),
        dict(at="finish",journal=[reserve,finish],pending=before,spool=spool,expected_finish=finish,linked_to="probe",link=deliver),
        dict(at="probe_ack",journal=[reserve,finish],pending=pending,spool=None,expected_finish=finish,linked_to="probe",link=deliver)]
    action_raw = '{"action":{"type":"end_run"},"notes":"keep the route"}'
    step_res = dict(reserve,reservation="action",purpose="step",i=21)
    step_attempt = dict(attempt,reservation="action",stdout_sha=digest(action_raw.encode()))
    step_finish = dict(finish,attempt=step_attempt)
    provenance = dict(raw=action_raw,valid=True,notes_sha=digest(pending["notes"].encode()),stdout_sha=step_attempt["stdout_sha"],
        system_sha=digest(system),user_sha=digest(user),prompt_bytes=len(system)+len(user),effort="high",exit_code=0,
        tool_attempts=0,overhead_tokens=None,quota=None,cred_rewritten=False,tokens=None,usage_missing=True,latency_ms=15,
        retries=0,model_reported="example",attempts=[step_attempt],runner=None)
    step_params = dict(act_params,provenance=provenance)
    step_output = dict(method="harness.act",params=step_params)
    scenarios.append(dict(at="act_ack",journal=[step_res,step_finish],pending=dict(pending,kind="step",i=21,forecasts=None,
        pending_probe=None,accepted=step_output),spool=None,expected_finish=step_finish,linked_to="step",link=step_params))
    quota = dict(attempt,outcome="quota",error="quota")
    retried = dict(attempt,invocation_id=2,attempt=2,reservation="shared",started_utc="2026-11-18T11:00:00Z")
    after_quota = dict(pending,invocation_ids=[1,2],pending_probe=dict(record,attempts=[quota,retried]))
    quota_resume = dict(before,invocation_ids=[1],active_ms=15,active_since=None,paused_until="2026-11-18T11:00:00Z")
    standalone = dict(reserve,reservation="preflight",purpose="canary",job_id=None,seed_ref=None,
                      i=None,system_sha=None,user_sha=None)
    empty_delivered = dict(finish,attempt=dict(attempt,reservation="preflight",user_sha=None),system_bytes=0,
                           delivered_system_sha=digest(b""),user_bytes=None,delivered_user_sha=None)
    blobs[digest(b"")]=""
    cases = dict(overflow=overflow,blobs=blobs,crashes=scenarios,history=history,controller=controller,
        spool=spool,standalone=[standalone,empty_delivered],quota_pause=dict(paused=quota_resume,
        journal=[reserve,dict(finish,attempt=quota),dict(reserve,invocation_id=2,attempt=2,reservation="shared",
            reserved_utc=quota_resume["paused_until"]),dict(finish,invocation_id=2,attempt=retried)],recovered=after_quota),
        exchanges=dict(lost_probe=lost_probe,terminal=terminal_exchanges,denied=denied,
        lost_act=[exchange("harness.act",step_params,result=done)]*2),
        denied=dict(probe=dict(spends=0,attempts=[],record=missing,continue_play=True),
                    action=dict(spends=0,attempts=[],abort=abort_params,continue_play=False)),
        due=[[0,0,20,True,"step",True],[0,300,19,True,"step",False],[149,451,1,True,"controller",True],
             [150,299,20,True,"controller",False],[149,151,0,True,"controller",False],[149,151,20,False,"step",False]],
        probe_cases=[])
    for value, target in ((raw,truth),("[]",truth),("{",truth),(None,truth),
                           ('{"hold_value":1,"p_hazard":1.0000000000000001}',dict(truth,fuel_to_surface=None,fuel_reason="bound"))):
        answer = probes.parse_answer(value)
        cases["probe_cases"].append(dict(raw=value,answers=answer,truth=target,scores=probes.score(answer,target)))
    (DATA/"recovery_vectors.json").write_bytes(request_canon(cases)+b"\n")


if __name__ == "__main__":
    make()
