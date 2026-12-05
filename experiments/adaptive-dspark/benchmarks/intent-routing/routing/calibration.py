"""Cross-fit the preregistered portable candidates after the measured headroom gate."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
from tokenizers import Tokenizer
from decision import HEADS, SLOT, SecondsModel, SwitchCosts, choose_head
from portable import FastTextLanguage, describe_request, parse, instruction
from rules import predict as rule_action

HERE=Path(__file__).resolve().parent
HEADROOM=HERE.parent/"headroom"
ACTIONS=HERE.parent/"actions"
OLD=HERE.parents[1]/"multidomain/calibration"
WORKSPACE=HERE.parents[4]
sys.path.insert(0,str(HERE.parents[2]/"src/adaptive-generation"))
from adaptive import chat_prompt


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def write(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")


def threshold_on_dev(items, detector):
    predictions=[]
    for row in items:
        parsed=parse(row["prompt"],row["action"])
        if row["format"]=="prose" and parsed.allow_language_detection:
            language,confidence=detector.predict(instruction(row["prompt"]))
            predictions.append(dict(id=row["id"],gold=row["output_language"],language=language,score=confidence))
    if not predictions:
        raise ValueError("No validation prompts require language inference")
    scores={t:sum((r["language"] if r["score"]>=t else "unknown")==r["gold"] for r in predictions)
            for t in (.80,.90,.95)}
    return dict(threshold=max(scores,key=lambda t:(scores[t],t)),eligible=len(predictions),correct=scores,
                predictions=predictions)


def load_trained(encoder, linear):
    from sentence_transformers import SentenceTransformer
    import torch
    from sklearn.linear_model import LogisticRegression
    torch.set_num_threads(4)
    if torch.get_num_interop_threads()!=1:
        torch.set_num_interop_threads(1)
    body=SentenceTransformer(str(encoder),device="cpu",local_files_only=True)
    body.max_seq_length=128
    body.eval()
    spec=read(linear)
    head=LogisticRegression()
    head.classes_=np.array(spec["classes"])
    head.coef_=np.asarray(spec["coef"])
    head.intercept_=np.asarray(spec["intercept"])
    head.n_features_in_=head.coef_.shape[1]
    def predict(text):
        vector=body.encode([text],batch_size=1,normalize_embeddings=True,show_progress_bar=False)
        return str(head.predict(vector)[0])
    return predict


def index(rows, name):
    records={}
    for row in rows:
        mode = row["mode"]
        if mode not in HEADS or (name and row["pass"]!=name):
            continue
        key=(row["id"],mode)
        assert key not in records
        records[key]=row
    return records


def targets(panel, records):
    result={}
    for row in panel:
        key=row["id"]
        result[key]={h:records[key,h]["timings"]["predicted_ms"]/1000 for h in HEADS}
    return result


def transition_samples(archive_path):
    cold,resident={},{}
    with tarfile.open(archive_path) as archive:
        members={m.name for m in archive.getmembers()}
        for b in range(1,9):
            files=[p.rsplit("/",1)[0] for p in members if p.startswith(f"A-{b}-try") and p.endswith("/stock.json")]
            folder,=[f for f in files if f+"/INVALID_POWER" not in members]
            def sample(head):
                with archive.extractfile(folder+"/"+head+".json") as stream:
                    return json.load(stream)["changes_us"]
            cold[b]={}
            for h in HEADS[1:]:
                first=sample(h)[0]
                assert first[:2]==[0,SLOT[h]]
                cold[b][h]=first[2]/1e6
            walk=sample("stock")[4:]
            convert={slot:h for h,slot in SLOT.items()}
            resident[b]={(convert[a],convert[z]):t/1e6 for a,z,t in walk}
            assert len(resident[b])==12
    return cold,resident


def switch_costs(samples, held_out=None):
    cold,resident=samples
    included=[b for b in range(1,9) if b!=held_out]
    return SwitchCosts({h:float(np.median([cold[b][h] for b in included])) for h in HEADS[1:]},
                       {pair:float(np.median([resident[b][pair] for b in included])) for pair in resident[1]})


def spec_costs(costs):
    return dict(cold_s=costs.cold_s,resident_s={a+"->"+b:v for (a,b),v in costs.resident_s.items()})


def load_costs(spec):
    return SwitchCosts(spec["cold_s"],{tuple(k.split("->")):v for k,v in spec["resident_s"].items()})


def replay(panel, features, model, costs, b_times, current="stock"):
    loaded={"stock"}
    counts=np.zeros(2,dtype=float)
    routes=[]
    for row in panel:
        uid=row["id"]
        req,allowed,simple=features[uid]
        head=choose_head(allowed,current,loaded,model.predict(req),costs) if model else simple
        dur=b_times[uid,head]["timings"]
        counts += (dur["predicted_n"]-1,dur["predicted_ms"]/1000)
        routes.append(head)
        current=head
        loaded.add(head)
    return counts.tolist(),routes


def make_options(hard, old, boundary, old_a, hard_a, hard_b, samples, length, classifiers, detector, threshold):
    """Use frozen texts and A targets. B timings enter only the replay score."""
    train_targets={**targets(old,old_a),**targets(hard,hard_a)}
    assert len(train_targets)==len(old)+len(hard)
    blocks=sorted({r["block"] for r in hard})
    assert blocks==list(range(1,9))
    result={}
    for classifier, predict in classifiers.items():
        labels={r["id"]:predict(r["prompt"]) for r in old+hard+boundary}
        for use_detector in (False,True):
            features={}
            for items,cap in ((old,128),(hard,1024),(boundary,1024)):
                for r in items:
                    uid=r["id"]
                    features[uid]=describe_request(r["prompt"],length(r["prompt"]),cap,lambda text:labels[uid],
                                                  detector if use_detector else None,threshold)
            for use_ridge in (False,True):
                key=f"{classifier}/{'fasttext' if use_detector else 'no-lid'}/{'ridge' if use_ridge else 'simple'}"
                block_scores={}
                for block in blocks:
                    held=[r for r in hard if r["block"]==block]
                    training=old+[r for r in hard if r["block"]!=block]
                    model=(SecondsModel.fit([features[r["id"]][0] for r in training],
                                            [train_targets[r["id"]] for r in training]) if use_ridge else None)
                    fold_costs=switch_costs(samples,block)
                    counts,route=replay(held,features,model,fold_costs,hard_b)
                    block_scores[block]=dict(tokens=counts[0],seconds=counts[1],heads=route,
                                             ids=[r["id"] for r in held],model=model.spec if model else None,
                                             switch_costs=spec_costs(fold_costs))
                training=old+hard
                final_model=(SecondsModel.fit([features[r["id"]][0] for r in training],
                                              [train_targets[r["id"]] for r in training]) if use_ridge else None)
                costs=switch_costs(samples)
                current="stock"
                loaded={"stock"}
                unsafe=[]
                for r in boundary:
                    req,allowed,simple=features[r["id"]]
                    head=(choose_head(allowed,current,loaded,final_model.predict(req),costs) if final_model else simple)
                    if r["expected"]=="stock" and head!="stock":
                        unsafe.append(r["id"])
                    current=head
                    loaded.add(head)
                result[key]=dict(classifier=classifier,fasttext=use_detector,ridge=use_ridge,blocks=block_scores,
                    tps=sum(s["tokens"] for s in block_scores.values())/sum(s["seconds"] for s in block_scores.values()),
                    unsupported_assignments=unsafe,model=final_model.spec if final_model else None)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--workspace",type=Path,default=WORKSPACE,
                        help="External workspace containing the LFM tokenizer and fastText binaries/weights")
    args=parser.parse_args()
    speed=read(HEADROOM/"summary.json")
    if not speed["section2_speed_gate"]:
        raise SystemExit("Section 2 did not meet its measured speed gate.")
    cls_results=read(ACTIONS/"summary.json")
    hard=read(HEADROOM/"calibration.json")
    old=[r for b in read(OLD/"panel.json") for r in b["items"]]
    record,=[r for r in read(HEADROOM/"runs.json") if r.get("answered")]
    raw=HEADROOM/record["rows"]
    assert sha(raw)==record["row_sha256"]
    hard_rows=[json.loads(line) for line in raw.read_text().splitlines()]
    old_rows=[json.loads(line) for line in (OLD/"rows.jsonl").read_text().splitlines()]
    hard_a,hard_b,old_a=index(hard_rows,"A"),index(hard_rows,"B"),index(old_rows,None)
    tok=Tokenizer.from_file(str(args.workspace/"experiments/drafter-pruning/local-assets/tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    def length(text):
        return len(tok.encode(chat_prompt(text),add_special_tokens=False).ids)
    for panel,times in ((old,old_a),(hard,hard_a),(hard,hard_b)):
        assert all(length(r["prompt"])==times[r["id"],h]["prompt_length"] for r in panel for h in HEADS)
    samples=transition_samples(HEADROOM/record["native_logs"])
    classifiers={"rules":rule_action}
    trained=None
    if cls_results["qualified"]:
        model_record,=[r for r in read(ACTIONS/"runs.json") if r.get("answered") and r["mode"]=="setfit"]
        encoder=Path.home()/".local/share/openresearch"/model_record["trained_encoder_location"]
        assert sha(encoder/"model.safetensors")==model_record["trained_encoder_sha256"]
        linear=ACTIONS/"data/setfit/linear.json"
        classifiers["setfit"]=load_trained(encoder,linear)
        trained={k:model_record[k] for k in ("run_id","trained_encoder_location","trained_encoder_sha256")}
        trained["linear_sha256"]=sha(linear)
    ft=read(HERE/"fasttext.json")
    binary=args.workspace/ft["local_binary"]
    weights=args.workspace/ft["local_weights"]
    assert sha(binary)==ft["binary_sha256"] and sha(weights)==ft["weights"]["sha256"]
    detector=FastTextLanguage(binary,weights)
    try:
        lang=threshold_on_dev(read(ACTIONS/"dev.json"),detector)
        options=make_options(hard,old,read(ACTIONS/"boundary.json"),old_a,hard_a,hard_b,samples,length,
                             classifiers,detector,lang["threshold"])
    finally:
        detector.close()
    qualified=[key for key,v in options.items() if not v["unsupported_assignments"]]
    best=max((options[key]["tps"] for key in qualified),default=None)
    near=[key for key in qualified if options[key]["tps"]>=.995*best]
    write(args.out,dict(headroom_source=record["run_id"],previous_calibration_rows_sha256=sha(OLD/"rows.jsonl"),
          fixed=speed["fixed"],setfit=trained,threshold=lang,candidates=options,eligible=qualified,within_half_percent=near,
          full_A_switch_costs=spec_costs(switch_costs(samples)),
          direct_winner=near[0] if len(near)==1 else None))
    print("CANDIDATES",len(options),"eligible",len(qualified),"near",near)


if __name__=="__main__":
    main()
