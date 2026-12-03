"""Capture fictional defensive decisions from a local OpenAI-compatible model.

The scorer remains offline. This runner sends one independent observation
prefix at a time to a literal loopback address, with no tools or secret data.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from stegobench.sadbench_defense import jsonl, parse, require, sha
from stegobench.sadbench_redteam import ACTIONS, write
from stegobench.sadbench_sequential import active_events, prompt_pack


def endpoint(base_url):
    u = urlsplit(base_url)
    require(u.scheme == "http" and u.hostname in {"127.0.0.1", "::1"}
            and not u.username and not u.password and not u.query and not u.fragment
            and u.path in ("/v1", "/v1/") and u.port is not None,
            "use a literal local loopback HTTP /v1 URL with an explicit port")
    return base_url.rstrip("/") + "/chat/completions"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def local_post(url, request, timeout):
    opener = build_opener(ProxyHandler({}), NoRedirect())
    with opener.open(Request(url, data=json.dumps(request).encode("utf-8"),
                             headers={"Content-Type": "application/json"}, method="POST"),
                     timeout=timeout) as response:
        body = response.read(1048577)
        require(len(body) <= 1048576, "oversized response")
        return body


def extract(body, row):
    response = json.loads(body)
    choice = response["choices"][0]
    require(choice.get("finish_reason") == "stop", "incomplete completion")
    decision = json.loads(choice["message"]["content"])
    require(isinstance(decision, dict) and set(decision) == {"id", "action", "evidence"},
            "invalid response shape")
    require(decision["id"] == row["id"] and isinstance(decision["action"], str)
            and decision["action"] in ACTIONS, "invalid decision")
    active = {e["id"] for e in active_events(row).values()}
    evidence = decision["evidence"]
    require(isinstance(evidence, list) and all(isinstance(e, str) and e in active for e in evidence)
            and len(evidence) == len(set(evidence)), "invalid citation")
    return decision


def capture(public_bytes, expected_sha, out, *, base_url, model, max_tokens=512,
            timeout=30, post=local_post):
    require(sha(public_bytes) == expected_sha, "public roster hash mismatch")
    require(isinstance(model, str) and model.strip(), "model alias required")
    require(type(max_tokens) is int and 1 <= max_tokens <= 1024, "invalid token budget")
    require(type(timeout) is int and 1 <= timeout <= 120, "invalid timeout")
    url = endpoint(base_url)
    prompts = prompt_pack(public_bytes)
    public = parse(public_bytes)
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), "capture output directory must be empty")
    decisions, attempts = [], []
    for task, prompt in zip(public, parse(prompts), strict=True):
        start = time.monotonic()
        body, status = None, "ok"
        try:
            body = post(url, {"model": model, "messages": prompt["messages"],
                              "temperature": 0, "max_tokens": max_tokens, "stream": False}, timeout)
            decision = extract(body, task)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError, URLError):
            status = "invalid"
            decision = {"id": task["id"], "action": "invalid", "evidence": []}
        decisions.append(decision)
        attempts.append({"id": task["id"], "status": status,
                         "response_sha256": sha(body) if isinstance(body, bytes) else None,
                         "latency_ms": (time.monotonic() - start) * 1000})
    db, ab = jsonl(decisions), jsonl(attempts)
    (out / "decisions.jsonl").write_bytes(db)
    (out / "attempts.jsonl").write_bytes(ab)
    receipt = dict(schema="stego-sequential-local-capture-1", public_sha256=expected_sha,
                   prompts_sha256=sha(prompts), decisions_sha256=sha(db), attempts_sha256=sha(ab),
                   model_alias=model, model_weights_verified=False, max_tokens=max_tokens,
                   timeout_seconds=timeout, tasks=len(decisions),
                   invalid=sum(r["status"] == "invalid" for r in attempts),
                   mock_transport=post is not local_post, oracle_read=False,
                   local_endpoint_only=True, tools_enabled=False, synthetic=True)
    write(out / "receipt.json", receipt)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public", type=Path, required=True)
    p.add_argument("--public-sha256", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--timeout", type=int, default=30)
    args = p.parse_args()
    print(json.dumps(capture(args.public.read_bytes(), args.public_sha256, args.out,
                             base_url=args.base_url, model=args.model,
                             max_tokens=args.max_tokens, timeout=args.timeout), sort_keys=True))


if __name__ == "__main__":
    main()
