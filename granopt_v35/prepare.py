"""Separate training replies from the benchmark replay service before learning."""
import json

import numpy as np

from granopt.common import LOCAL, SEEDS, digest, read_json, write_json
from granopt.data import official, index_records, training_arrays
from granopt_v26.prepare import split, SIZE
from granopt_v27.prepare import CACHE

HOME = LOCAL/"v35"


def clean(raw):
    """Retain only the selected model's own visible text, never user or tool messages."""
    if type(raw) is str:
        return raw
    if type(raw) is not list:
        return ""
    return "\n".join(m["content"] for m in raw if isinstance(m,dict)
        and m.get("role")=="assistant" and isinstance(m.get("content"),str)
        and m["content"].strip() and not m.get("tool"))


def prepare():
    loader = official()
    names = loader.filters["models"]
    recs = []
    for r in loader.load_records_iter():
        r.prediction = r.ground_truth = r.origin_query = ""
        r.raw_output = clean(r.raw_output)
        recs.append(r)
    keys,by_id,available = index_records(recs,names)
    if len(recs)!=161520 or len(keys)!=12448:
        raise ValueError("Unexpected snapshot")
    for seed in SEEDS:
        tr,te = loader.split_by_dataset_then_prompt(recs,train_ratio=.7,random_seed=seed,ood_datasets=[])
        a,b,_ = split(keys,tr,te)
        folder = HOME/str(seed)
        folder.mkdir(exist_ok=True,parents=True)
        base = CACHE/str(seed)
        y,cost = training_arrays([keys[i] for i in a],by_id,names)
        with np.load(base/"train.npz") as data:
            assert names==data["models"].tolist() and int(data["seed"])==seed
            np.testing.assert_array_equal(data["task"],[keys[i][0] for i in a])
            np.testing.assert_array_equal(data["available"],available[a])
            np.testing.assert_array_equal(data["y"],y)
            np.testing.assert_array_equal(data["cost"],cost)
        if len(b)!=SIZE or [list(keys[i][:3]) for i in b]!=read_json(base/"join.json"):
            raise ValueError("Query ordering mismatch")
        with np.load(base/"query.npz") as query:
            np.testing.assert_array_equal(query["available"],available[b])
        with (folder/"train.jsonl").open("wb") as f:
            for i in a:
                table = by_id[keys[i]]
                replies = [table[name].raw_output if name in table else "" for name in names]
                f.write(json.dumps([keys[i][3],replies],ensure_ascii=False).encode("utf-8")+b"\n")
        write_json(folder/"prompts.json",[keys[i][3] for i in b])
        # Keep the response cache private to the evaluator. The public callback
        # serves one already-selected candidate at a time, after logging its ID.
        offsets = np.full((len(b),len(names),2),-1,np.int64)
        with (folder/"replay.bin").open("wb") as f:
            for j,i in enumerate(b):
                for k,name in enumerate(names):
                    if name in by_id[keys[i]]:
                        raw = by_id[keys[i]][name].raw_output.encode("utf-8")
                        offsets[j,k] = f.tell(),len(raw)
                        f.write(raw)
        np.save(folder/"offsets.npy",offsets)
        files = {p:digest(folder/p) for p in ("train.jsonl","prompts.json","replay.bin","offsets.npy")}
        write_json(folder/"adapter.json",dict(seed=seed,base=digest(base/"split.json"),files=files))
        print("Separated responses",seed,len(a),len(b),flush=True)


if __name__=="__main__":
    prepare()
