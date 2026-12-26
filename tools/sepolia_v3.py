"""
Redeploy on Sepolia as ZKKGVerifyV3 and re-log the same 30 real predictions.

The V2 deployment (results/sepolia_log.json) already holds 30 CompGCN
predictions on FB15k-237. This script reads them back from the V2 contract
(public data, no key), checks each against the stored prediction hash, and
re-proves exactly those predictions for the new V3 deployment, so the V3 log
is comparable record for record. The weight digest is the same SHA-256 of the
trained weights; the commitment gets fresh randomness, as any new
registration would. No training is needed.

    python tools/sepolia_v3.py --dry-run          # no key: read, rebuild, prove
    $env:SEPOLIA_PRIVATE_KEY = "0x..."             # throwaway Sepolia account
    python tools/sepolia_v3.py                     # deploy V3, register, log 30

Writes results/sepolia_log_v3.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.sepolia_module import PUBLIC_RPCS, SepoliaBackend  # noqa: E402
from src.solidity import compile_contract  # noqa: E402
from src.zkp_module import (  # noqa: E402
    commit_model,
    deployment_domain,
    generate_proof,
    hash_prediction,
    verify_proof,
)

V2_LOG = ROOT / "results" / "sepolia_log.json"
OUT = ROOT / "results" / "sepolia_log_v3.json"


def read_v2_records(rpc: str | None, address: str, n: int) -> list[dict]:
    from web3 import Web3

    abi, _ = compile_contract("ZKKGVerifyV2.sol", "ZKKGVerifyV2")
    errors = []
    for url in ([rpc] if rpc else PUBLIC_RPCS):
        try:
            w3 = Web3(Web3.HTTPProvider(url, request_kwargs={"timeout": 30}))
            c = w3.eth.contract(address=Web3.to_checksum_address(address), abi=abi)
            count = c.functions.getRecordCount().call()
            break
        except Exception as exc:  # noqa: BLE001 - try the next public RPC
            errors.append(f"{url}: {exc}")
    else:
        raise RuntimeError("No usable Sepolia RPC:\n  " + "\n  ".join(errors))
    print(f"[v2] {address}: {count} records (via {url})")
    out = []
    for i in range(min(n, count)):
        r = c.functions.getRecord(i).call()
        out.append({"modelId": r[0], "triple": (r[1], r[2], r[3]), "score_int": r[4],
                    "aux": bytes(r[5]), "predHash": "0x" + bytes(r[6]).hex()})
    return out


def rebuild_proofs(records: list[dict], mc, domain: bytes) -> list:
    proofs = []
    for i, r in enumerate(records):
        score = r["score_int"] / 1_000_000  # scale_score rounds it back to score_int
        if hash_prediction(r["triple"], score, r["aux"]) != r["predHash"]:
            raise RuntimeError(f"record {i}: rebuilt prediction does not match the V2 hash")
        p = generate_proof(mc, score, r["triple"], r["modelId"], domain=domain, aux=r["aux"])
        if not verify_proof(p):
            raise RuntimeError(f"record {i}: python rejected the rebuilt proof")
        proofs.append(p)
    return proofs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="no key, no transactions")
    ap.add_argument("--private-key", default=None, help="else SEPOLIA_PRIVATE_KEY")
    ap.add_argument("--rpc", default=None)
    ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args()

    v2 = json.loads(V2_LOG.read_text(encoding="utf-8"))
    digest = v2["context"]["model_fingerprint"]
    model_id = v2["transactions"][0]["model_id"]
    records = read_v2_records(args.rpc, v2["summary"]["contract_address"], args.n)
    if any(r["modelId"] != model_id for r in records):
        raise RuntimeError("V2 records belong to more than one model")
    mc = commit_model(digest, model_id)

    if args.dry_run:
        fake = deployment_domain(11155111, "0x" + "11" * 20)
        rebuild_proofs(records, mc, fake)
        print(f"[dry-run] {len(records)} predictions rebuilt; each matches its V2 hash and "
              "re-proves for a V3 domain. Nothing was sent.")
        return

    sep = SepoliaBackend(rpc_url=args.rpc, private_key=args.private_key, version="v3")
    sep.deploy()
    sep.assert_generator_parity()
    reg = sep.register_model(mc)
    proofs = rebuild_proofs(records, mc, sep.domain())
    sep.assert_digest_parity(proofs[0])
    verify_only = sep.estimate_verify_gas(proofs[0])
    for i, p in enumerate(proofs):
        t = sep.log_verification(p)
        print(f"  record {i:2d}  gas {t.gas_used:,}  block {t.block_number}")

    sep.save_log(str(OUT), extra={
        "contract_version": "v3",
        "proof_source": "the 30 real CompGCN predictions of the V2 log, re-proved for V3",
        "v2_contract": v2["summary"]["contract_address"],
        "model": model_id,
        "model_fingerprint": digest,
        "registration": reg,
        "verify_only_gas": verify_only,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    s = sep.summary()
    print(f"\n[v3] {s['num_tx']} records, steady {s['steady_state_avg_gas']:,.0f} gas, "
          f"all succeeded: {s['all_tx_succeeded']}")
    print(f"[v3] https://sepolia.etherscan.io/address/{s['contract_address']}")
    print(f"[v3] written to {OUT}")


if __name__ == "__main__":
    main()
