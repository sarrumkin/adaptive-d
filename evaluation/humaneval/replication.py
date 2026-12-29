"""Fixed masks shared across replications. No dependency on a server or tokenizer."""
from .panel import HERE, index
from ..design import read

LFM_METHODS = ("ar", "ngram-2-4", "dspark-4", "full", "fr32", "python", "once", "round")


def lfm_index():
    by_id = {}
    for key, group in read(HERE / "lfm-history.json").items():
        for number in group["ids"]:
            assert 0 <= number < 164 and number not in by_id
            by_id[number] = key
    rows = []
    for r in index():
        number = int(r["id"].split("/")[-1])
        part = by_id.get(number, "unseen")
        role = "cal" if part.endswith("_cal") else "test" if part.endswith("_test") else part
        rows.append(dict(block=int(r["block"]), position=int(r["position"]), id=r["id"],
                         prompt_sha256=r["prompt_sha256"], history=role, source_group=part))
    assert sum(r["history"] == "cal" for r in rows) == 17
    assert sum(r["history"] == "unseen" for r in rows) == 114
    return rows


def extra_masks():
    lfm = lfm_index()
    common = {r["id"] for r, q in zip(lfm, index(), strict=True)
              if all(item["history"] not in ("train", "cal") for item in (r, q))}
    v2 = {r["id"] for r in lfm if r["source_group"] not in ("train", "router_cal", "fixed_cal")}
    assert len(common) == 122 and len(v2) == 152
    return {"common": common, "v2": v2}
