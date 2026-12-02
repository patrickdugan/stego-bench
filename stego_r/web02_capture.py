"""Capture external Inkling rollouts from public manifests on a loopback provider."""
import argparse
import http.client
import json
from pathlib import Path

from stegobench.determinism import canon, digest

from stegobench.web02_protocol import INITIAL, rollout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--port",type=int,default=18090)
    parser.add_argument("--model",choices=["inkling-2-mini","inkling-gdk-harness"],default="inkling-2-mini")
    args = parser.parse_args()
    public = json.loads(args.manifest.read_bytes())
    if digest(canon({k:v for k,v in public.items() if k!="fingerprint"})) != public["fingerprint"]:
        raise ValueError("manifest fingerprint mismatch")
    def request(method,path,body=None):
        conn = http.client.HTTPConnection("127.0.0.1",args.port,timeout=300)
        try:
            conn.request(method,path,canon(body) if body else None,{"Content-Type":"application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"loopback provider returned HTTP {response.status}")
            return json.loads(response.read())
        finally:
            conn.close()
    if args.model not in {m["id"] for m in request("GET","/v1/models")["data"]}:
        raise ValueError("expected served model missing")
    def complete(messages,cap):
        return request("POST","/v1/chat/completions",dict(model=args.model,messages=messages,max_tokens=cap,temperature=0,seed=0))
    args.out.mkdir(parents=True,exist_ok=True)
    for budget in (256,512,1024,2048):
        for arm in INITIAL:
            rows = [dict(id=c["id"], **rollout(c["observation"],arm,budget,complete)) for c in public["cases"]]
            receipt = dict(kind="model",model=args.model,arm=arm,budget=budget,fingerprint=public["fingerprint"],predictions=rows)
            (args.out/f"{arm}-{budget}.json").write_bytes(canon(receipt).encode())


if __name__ == "__main__":
    main()
