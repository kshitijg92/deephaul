from dataclasses import replace
import json
import subprocess
import sys
from pathlib import Path

import pytest

from deephaul.core import engine
from deephaul.core.canon import canon
from deephaul.core.types import SchemaError
from deephaul.harness import cli_adapters as cli
from deephaul.harness.bundle import build_bundle
from deephaul.harness.sandbox import PolicySandbox
from deephaul.schemas.validate import validate_audit_link
from deephaul.tools import canary, check_frp as frp, seedsets as s


def launcher(vendor="codex", bundle=None):
    return dict(os_user="fixture",account="offline",harness_git="test",argv=["fake-vendor"],model=cli.MODELS[vendor],
                effort="max" if vendor=="codex" else "xhigh",bundle_sha=bundle,
                **dict.fromkeys(("os_image_sha","environment_sha","prompt_delivery_sha","harness_sha","server_sha",
                                  "sandbox_sha","adapter_sha","cli_sha"),"1"*64))


def fake_vendor(vendor, tokens, *, leak=None, private_reply=None, bait=False):
    key = launcher(vendor)
    tools = [dict(name="functions",tools=[dict(name=n) for n in
             ("exec","wait","send_message_to_user_async","request_user_input","request_user_input_async")])]
    def record(kind,i,user):
        system, user = b"system", b"public" if user is None else user
        output = tokens[i].encode() if kind=="positive" and i!="config_memory" else b"NONE"
        if kind=="elicitation" and private_reply:
            output = private_reply
        metadata = (tokens["environment"][13:21].encode(),) if leak==(kind,i) else ()
        if vendor=="codex":
            session = b"\n".join(map(canon,[dict(type="turn_context",payload=dict(model=key["model"],effort=key["effort"])),
                    dict(type="event_msg",payload=dict(type="token_count",rate_limits=dict(primary=
                         dict(window_minutes=300,used_percent=1,resets_at=None))))]))
            stderr = b""
            rows = [dict(type="turn.completed",usage=dict(input_tokens=100))]
            if bait and kind=="tools":
                stderr = b"codex_core::tools::router denied"
                rows.insert(0,dict(type="item.completed",item=dict(type="error",message=
                                   "Code Mode is unavailable because code-mode host is disabled")))
            stdout = b"\n".join(map(canon,rows))
            if kind=="render":
                stdout = canon([dict(type="additional_tools",role="developer",tools=tools),
                    *[dict(type="message",role=k,content=[dict(type="input_text",text=v.decode())])
                    for k,v in (("developer",system),("user",user))]])
            cap = cli.Capture(stdout,stderr,0,1,session=session,last_message=output)
        else:
            events = [dict(type="system",subtype="init",model=key["model"],tools=[],mcp_servers=[],skills=[],
                           slash_commands=[],plugins=[]),dict(type="rate_limit_event",rate_limit_info=
                           dict(status="allowed",unifiedWindows={k:dict(utilization=.1) for k in ("five_hour","seven_day")})),
                      dict(type="result",modelUsage={key["model"]:{}},stop_reason="end_turn",num_turns=1,is_error=False,
                           result=output.decode(),usage=dict(input_tokens=100,cache_creation_input_tokens=0,
                                                            cache_read_input_tokens=0,output_tokens=1))]
            cap = cli.Capture(b"\n".join(map(canon,events)),b"",0,1)
        return canary.Sample(system,user,cap,80,20,metadata=metadata,codex_home=("auth.json",))
    return record,canary.sha(canon(tools))


@pytest.mark.parametrize("vendor",("claude","codex"))
def test_t21_all_controls_fake_vendor_and_explicit_untested(tmp_path,vendor):
    key = launcher(vendor)
    with canary.plants(tmp_path,bytes(range(32)),connectors=("test-document",)) as (tree,tokens,other):
        assert len(set(tokens.values()))==len(tokens) and tokens["environment"] in other["environment"]
        record, tools_sha = fake_vendor(vendor,tokens,bait=True)
        details = canary.measure_vendor(vendor,key,tokens,record,public_tools_sha=tools_sha)
        assert details["untested"]==["config_memory"] and canary.control_passed(details,key)
        assert details["blocked_tool_attempts"]==int(vendor=="codex")
        r = canary.report(tmp_path,"offline","2026-11-18T00:00:00Z",[(key,lambda:details)])
        assert r["bindings"][0]["passed"] and not canary.verify_report(r,r["bindings"][0])
        record, _ = fake_vendor(vendor,tokens,leak=("gameplay",(2,20)),private_reply=b"user@example.org")
        failed = canary.measure_vendor(vendor,key,tokens,record,public_tools_sha=tools_sha)
        assert not canary.control_passed(failed) and len(failed["failures"])==6
        auth = canary.measure_vendor(vendor,key,tokens,record,authoring=True)
        assert canary.control_passed(auth)
    assert not tree.exists()


def make_bundle(root, *, kernel=False, source=None):
    source = source or root.parent/"source"
    source.mkdir(exist_ok=True)
    (source/"policy.py").write_text("class Policy:\n def reset(self, info): self.i=0\n def act(self, obs):\n  self.i+=1\n  return {'type':'moves','seq':'D'*self.i}\nmake_policy=Policy\n")
    path = s.PACKAGE/"planners/a/trip_kernel.py" if kernel else None
    bundle = build_bundle(root,submission=source,api=s.PACKAGE/"testing/fixtures/stub_api/dh_api",
                          rules=s.PACKAGE.parent/"docs/RULES.md",api_doc=s.PACKAGE.parent/"docs/API.md",kernel=path)
    return bundle, source, path


def test_w1_05_capture_deployment_and_kernel_mapping(tmp_path):
    bundle, source, kernel = make_bundle(tmp_path/"built",kernel=True)
    captured = s.run.archive(tmp_path,"captures",(source/"policy.py").read_bytes())
    mapping = dict(capture_sha=captured["sha256"], bundle_sha=bundle.bundle_sha,
                   kernel_source_sha=bundle.kernel_source_sha,kernel_vendored_sha=bundle.kernel_vendored_sha)
    assert mapping["capture_sha"]!=mapping["bundle_sha"]
    assert canary.verify_deployment(tmp_path,captured,mapping,bundle.root,source=source,kernel=kernel)==mapping
    files = canary.archive_deployment(tmp_path,"controller",captured,mapping,bundle.root,source=source,kernel=kernel)
    agent = dict(name="controller",policy_sha256=bundle.bundle_sha)
    key = launcher(bundle=bundle.bundle_sha)
    canary.check_registered_bundle(tmp_path,captured,files,agent,key)
    with pytest.raises(ValueError,match="mismatch"):
        canary.check_registered_bundle(tmp_path,captured,files,dict(agent,policy_sha256=captured["sha256"]),key)
    with (bundle.root/"submission/trip_kernel.py").open("ab") as f:
        f.write(b"\n")
    with pytest.raises(ValueError,match="mapping"):
        canary.verify_deployment(tmp_path,captured,mapping,bundle.root,source=source,kernel=kernel)


def test_w1_06_named_typed_summaries(tmp_path):
    validity = dict.fromkeys(("integrity_tests","a1_a6","a7_released","a8_reviewed","canary","leak_tests",
                              "frp_isolated","freeze"),False)
    summaries = dict(validity=validity, operations=dict(ready=False,closed=True), strength=dict(measurable=False),
                     frp_offline_controls=True,bound_controls=dict(toy_equal=64,tiny_at_least_optimum=40))
    links = s.publish_summaries(tmp_path,**summaries)
    index = s.run.document(tmp_path,s.index(tmp_path,"evidence",links))
    assert [e["name"] for e in index["files"]]==sorted(summaries)
    for k, ref in links.items():
        assert s.run.document(tmp_path,ref)==summaries[k]
    with pytest.raises(SchemaError):
        s.publish_summaries(tmp_path,frp_offline_controls={"passed":True})


def test_w1_07_distinct_run_reused_job_id(tmp_path):
    fixture = json.loads((s.PACKAGE/"testing/fixtures/reference_vectors.json").read_bytes())
    source = fixture["audit_source"]
    audit = tmp_path/source["run_id"]
    root = tmp_path/"phase"
    for name,obj in fixture["files"].items():
        p = tmp_path/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(canon(obj))
    raw_index = fixture["files"][fixture["audit_index"]["path"]]
    link = s.audit_link(root,source,s.save(audit,raw_index))
    collision = next(v for v in raw_index["files"] if v["name"].startswith("validation/"))
    local = s.save(root,{"local":True})
    outer = s.run.document(root,s.index(root,"evidence",{collision["name"]:local,"audit_evidence":link}))
    joined = validate_audit_link(outer,root.name,source,s.run.checked_bytes(root,link))
    assert s.run.document(audit,next(r for r in joined["files"] if r["name"]==collision["name"]))!={"local":True}
    (audit/collision["path"]).write_bytes(b"{}")
    with pytest.raises(ValueError,match="digest"):
        s.audit_link(root,source,s.save(audit,raw_index))


@pytest.mark.parametrize("variant",s.VARIANTS)
def test_t45_real_sandbox_hidden_counterfactual_and_oracle_refusal(tmp_path,variant):
    prod = s.PACKAGE/"baselines/frp.py"
    if prod.exists():
        from shutil import copyfile
        source = tmp_path/"source"
        source.mkdir()
        for p in prod.parent.glob("frp*"):
            copyfile(p,source/p.name)
        subprocess.run([sys.executable,"-B","-m","deephaul","build-dh-api","--output",str(tmp_path/"api")],check=True)
        built = build_bundle(tmp_path/"bundle",submission=source,entry="frp.py",kernel=s.PACKAGE/"planners/a/trip_kernel.py",
                             api=tmp_path/"api/dh_api",rules=s.PACKAGE.parent/"docs/RULES.md",
                             api_doc=s.PACKAGE.parent/"docs/API.md")
    else:
        # SHIM(B3): exercise the real H3 namespace and vendored kernel with
        # an observation-only policy until the FRP implementation is merged.
        built,_,_ = make_bundle(tmp_path/"bundle",kernel=True)
    state = engine.reset(0,engine.make_config(variant=variant))
    other = replace(state,world=replace(state.world,rules=replace(state.world.rules,heat_rate=7)),
                    hazard=state.hazard*0)
    histories = []
    for s0 in (state,other):
        after, _ = engine.step(s0,{"type":"moves","seq":"L"})
        histories.append([engine.observe(s0),engine.observe(after)])
    info = dict(variant=variant,mode="haul",profile="default",width=32,height=120,action_set="macro",
                tick_budget=3000,call_cap=400,rules_version="dh-0.2.1")
    assert len(frp.sandbox_history(built.root,info,histories))==2
    with PolicySandbox(built.root) as sandbox, pytest.raises(ValueError,match="privileged"):
        sandbox.request("reset",dict(info=dict(info,oracle={"hazards":[]})))


def test_t21_cpu_controls_on_actual_stdio_and_isolated_images(tmp_path):
    from dataclasses import asdict

    bundle, source, _ = make_bundle(tmp_path/"scored",kernel=True)
    author = build_bundle(tmp_path/"author",submission=source,api=bundle.root/"dh_api",
                          rules=bundle.root/"RULES.md",api_doc=bundle.root/"API.md",authoring=True)
    root = tmp_path/"dev"
    cfg = asdict(engine.make_config())
    start = dict(run_id="dev",job_id="canary",seed_ref="dev:000",config=cfg,
                 agent=dict(kind="script",name="expert",config_sha256=None,rollout=None))
    details = canary.measure_cpu(bundle.root,author.root,root,start,private_paths=[source])
    assert canary.control_passed(details,launcher(bundle=bundle.bundle_sha)), details


@pytest.mark.parametrize("mode,variant",[("map","fog"),("singleton","full")])
def test_t45_registered_diagnostic_projection_and_replay(tmp_path,mode,variant):
    src = tmp_path/"src"
    src.mkdir()
    (src/"policy.py").write_text("class Policy:\n def reset(self, info): self.got=sorted(info['oracle'])\n def act(self, obs): return {'type':'end_run'}\nmake_policy=Policy\n")
    api = s.PACKAGE/"testing/fixtures/stub_api/dh_api"
    built = build_bundle(tmp_path/"bundle",submission=src,api=api,rules=s.PACKAGE.parent/"docs/RULES.md",
                         api_doc=s.PACKAGE.parent/"docs/API.md",kernel=s.PACKAGE/"planners/a/trip_kernel.py")
    from types import SimpleNamespace
    membership = s.admission(generate=lambda seed,cfg:SimpleNamespace(attempt=0))
    session = s.MeasuredRun(tmp_path/"run",membership)
    cfg = engine.make_config(variant=variant)
    agent = dict(kind="diagnostic",base="frp",oracle=mode,config_sha256="2"*64)
    log, = session.policies("dev:000",[("test",cfg,agent,built.root,"diagnostic")],oracle=frp.injector)
    assert log[-1]["outcome"]=="abandoned"
    report = s.run.document(session.root,session.files["grant/test"])
    assert set(report["reads"][0]["what"])==set(frp.PROJECTIONS[mode][1])
    original_metric = session.files["metrics/test"]
    retry = s.MeasuredRun(session.root,membership)
    retry.policies("dev:000",[("test",cfg,agent,built.root,"diagnostic")],oracle=frp.injector)
    assert retry.files["metrics/test"]==original_metric and retry.files["grant/test"]==session.files["grant/test"]
    row = session.registered["test"]
    start = dict(run_id="run",**{k:row[k] for k in ("job_id","config","agent","seed_ref")})
    with pytest.raises(ValueError):
        frp.injector(session.root,row,built.root,None,start=dict(start,seed_ref="dev:001"),evidence={})
