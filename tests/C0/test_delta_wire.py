from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import pytest

from deephaul.core.canon import request_canon,strict_loads
from deephaul.core.types import SchemaError
from deephaul.schemas.validate import validate
from deephaul.testing import stub_probes as P
from deephaul.testing.stub_rpc import make_client,RpcError
from spec_checks.econ_rerun import report as econ

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"deephaul/testing/fixtures"
REC=strict_loads((DATA/"recovery_vectors.json").read_bytes())


def test_frozen_econ_counts_and_a8_decision():
    ledger=json.loads((ROOT/"spec_checks/econ_rerun/ledger.json").read_bytes())
    frozen=ROOT/"docs/econ/v02/spec_checks/econ_rerun/economy_results.json"
    assert sha256(frozen.read_bytes()).hexdigest()==ledger["source_sha"]
    for v,rows in ledger["variants"].items():
        winners=rows["winners"]
        assert [w["seed"] for w in winners]==list(range(128))
        old=json.loads(frozen.read_bytes())["draws" if v=="fog" else "full_draws"]["rows"]
        assert [w["haul"] for w in winners]==[w["haul"] for w in old]
        assert rows["stock_dig_draws"]==sum("stock" in w["used"] for w in old)
        for scope,n in (("durable",23),("all paid",29)):
            vector=rows["scopes"][scope]
            assert len(vector)==n
            for r in vector:
                k=r["sku"]
                count=sum(k in w["paid"] for w in winners)
                assert r==dict(sku=k,count=count,draws=128,zero=count==0,high=k not in ("shield.1","shield.2") and 20*count>19*128)
    v=json.loads((ROOT/"spec_checks/econ_rerun/scope_vectors.json").read_bytes())
    for q in v["q10_examples"]:
        validate("q10_decision",q)
    for r in v["thresholds"]:
        rows=econ.frequencies([{r["sku"]:1}]*r["count"]+[{}]*(r["draws"]-r["count"]))
        assert r in rows["durable"] and r in rows["all paid"]
    steps=[dict(rec="step",parsed={"type":"scan"},observation=dict(status=dict(tick=s["tick"],bits={"active":"stock"})),
                reply_full=dict(events=s["events"])) for s in v["winning_steps"]]
    assert econ.first_buys(steps)==v["expected_first_ticks"]
    pairs=[]
    for seed in range(32):
        pair={}
        for p in ("P_A","P_B"):
            pair[p]=[dict(rec="header",seed_ref=f"dev:{seed:03d}",job_id=f"{p}-{seed}",initial_observation=steps[0]["observation"]),*steps,
                     dict(rec="final",outcome="arrived",haul=1+int(p=="P_B" and seed==1),tick=9,calls=4)]
        pairs.append(pair)
    report=econ.a8_report(pairs)
    assert report["stock_dig"]==[True]*32 and report["winners"][:2]==["P_A-0","P_B-1"]
    assert next(r["first_ticks"] for r in report["scopes"]["all paid"] if r["sku"]=="fuel_cell")==[4]*32


@pytest.mark.parametrize("scenario",list(REC["exchanges"]))
def test_trusted_rpc_exchanges(scenario):
    rows=REC["exchanges"][scenario]
    rpc=make_client(rows)
    for row in rows:
        method,params=row["method"],row["params"]
        stem="rpc_"+method.replace(".","_")
        frame=dict(id=1,jsonrpc="2.0")
        validate(stem+"_request",dict(frame,method=method,params=params))
        if "error" in row:
            with pytest.raises(RpcError) as err:
                rpc(method,params)
            assert err.value.code==row["error"]["code"] and err.value.message==row["error"]["message"]
            validate("rpc_error",dict(frame,error=row["error"]))
        else:
            res=rpc(method,params)
            assert res==row["result"]
            validate(stem+"_result",dict(frame,result=res))
            if method=="episode.resume":
                assert res["history"]==REC["history"][-12:] and res["notes"]=="keep the route"
                assert [r["plan_id"] for r in res["history"]]==[f"p-{n:04d}" for n in range(9,21)]
    if scenario=="lost_probe":
        assert rows[1]==rows[3] and rows[2]["result"]["last_probe_i"]==20
    if scenario=="denied":
        assert REC["denied"]["action"]["attempts"]==REC["denied"]["probe"]["record"]["attempts"]==[]


def test_probe_track_scores_and_large_exact_answers():
    for args in REC["due"]:
        assert P.due(*args[:-1]) is args[-1]
    for r in REC["probe_cases"]:
        a=P.parse_answer(r["raw"])
        assert a==r["answers"]
        scores=P.score(a,r["truth"])
        for k in ("fuel_rel_err","brier","log_loss","value_rel_err"):
            assert scores[k] is None if r["scores"][k] is None else scores[k]==pytest.approx(float(r["scores"][k]))
        assert scores["malformed"]==r["scores"]["malformed"]
    raw='{"hold_value":1e309,"p_hazard":0.1000000000000000001,"extra":42}'
    answer=P.parse_answer(raw)
    validate("runner_probe_response",dict(id=1,result=strict_loads(raw),error=None))
    validate("recorded_probe_answer",answer)
    with pytest.raises(SchemaError):
        validate("probe_answer",answer)
    record=dict(REC["controller"]["record"],raw=raw,answers=answer)
    row=dict(record,rec="probe",prev="0"*64)
    row["hash"]=sha256(request_canon(row)).hexdigest()
    validate("log_probe",row)
    assert request_canon(strict_loads(request_canon(row)))==request_canon(row)
    assert P.score(answer,record["truth"])["value_rel_err"]==1


@pytest.mark.parametrize("case",REC["crashes"],ids=lambda c:c["at"])
def test_spend_completion_delivery_join(case):
    journal=deepcopy(case["journal"]);pending=deepcopy(case["pending"])
    for r in journal:
        validate("invocation_record",r)
    validate("pending_call",pending)
    validate("pending_probe",REC["controller"])
    reserve=journal[0]
    assert reserve["i"]==pending["i"] and reserve["job_id"]==pending["job_id"]
    ids=[r["invocation_id"] for r in journal if r["rec"]=="reserve"]
    assert ids==[1]
    for _ in range(2):
        pending["invocation_ids"]=ids
        if case["spool"]:
            validate("completion_spool",case["spool"])
            pending["accepted"]=case["spool"]["accepted"]
        finish=case["spool"]["finish"] if case["spool"] else case["expected_finish"]
        if not any(r["rec"]=="finish" for r in journal):
            journal.append(finish)
    assert len(journal)==2 and journal[1]==case["expected_finish"]
    f=journal[1]
    validate("invocation_record",f)
    for field in ("system","user"):
        sha=f["delivered_"+field+"_sha"]
        if sha is None:
            assert f[field+"_bytes"] is None
        else:
            payload=REC["blobs"][sha].encode()
            assert f[field+"_bytes"]==len(payload) and sha256(payload).hexdigest()==sha==reserve[field+"_sha"]
    where=case["linked_to"]
    linked=case["link"]["record" if where=="probe" else "provenance"] if where!="attempt_final" else case["link"]
    assert linked["attempts"]==[f["attempt"]]
    assert f["attempt"]["attempt"]==reserve["attempt"] and f["attempt"]["reservation"]==reserve["reservation"]
    if case["at"]=="reserve":
        assert f["attempt"]["outcome"]==f["attempt"]["error"]=="interrupted"
        with pytest.raises(SchemaError):
            validate("cli_attempt",dict(f["attempt"],latency_ms=0))
    elif where=="probe":
        assert pending["accepted"]["params"]["raw"]==linked["raw"] and pending["i"]==20
    else:
        assert pending["accepted"]["params"]==case["link"] and pending["i"]==21
    with pytest.raises(SchemaError):
        validate("invocation_record",dict(f,system_bytes=0,delivered_system_sha=None))


def test_quota_pause_preserves_ordinals_and_empty_delivery():
    pause=REC["quota_pause"]
    for r in pause["journal"]+REC["standalone"]:
        validate("invocation_record",r)
    for p in (pause["paused"],pause["recovered"]):
        validate("pending_call",p)
    assert pause["paused"]["paused_until"]==pause["journal"][2]["reserved_utc"]
    r=pause["recovered"]
    assert r["invocation_ids"]==[x["invocation_id"] for x in pause["journal"] if x["rec"]=="reserve"]==[1,2]
    assert r["pending_probe"]["attempts"]==[x["attempt"] for x in pause["journal"] if x["rec"]=="finish"]
    assert [a["reservation"] for a in r["pending_probe"]["attempts"]]==["probe","shared"]
    empty=REC["standalone"][1]
    assert empty["system_bytes"]==0 and empty["delivered_system_sha"]==sha256(b"").hexdigest()
    assert empty["user_bytes"] is empty["delivered_user_sha"] is None
