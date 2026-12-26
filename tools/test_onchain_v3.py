"""
Local test of ZKKGVerifyV3 in an in-memory EVM (eth-tester / py-evm) --
no testnet, no private key. V3 closes the two gaps V2 disclosed:

  R. Replay      -- the challenge now includes block.chainid and address(this),
                    so a proof accepted by one deployment fails on another
                    deployment, on another chain id, and as a V2-style proof.
  F. Front-run   -- registerModel needs a proof of knowledge of the opening
                    bound to msg.sender, so a registration copied from the
                    mempool and resent from another address reverts.

Plus the V2 checks: digest parity with src/zkp_module.py, single-shot
registration, completeness, the six adversaries, an invalid proof leaving no
record, and gas against V1 and V2 deployed on the same chain.

Usage:
    python tools/test_onchain_v3.py
    python tools/test_onchain_v3.py --num 8 --json results/onchain_verifier_test_v3.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.zkp_module import (  # noqa: E402
    ADVERSARIES,
    H_X,
    H_Y,
    commit_model,
    deployment_domain,
    generate_proof,
    hash_challenge,
    hash_registration_challenge,
    registration_proof,
    verify_proof,
)
from tools.test_onchain_verifier import build_chain, deploy  # noqa: E402

MODEL_ID = "CompGCN"


def reverts(fn) -> bool:
    try:
        fn()
    except Exception:
        return True
    return False


def reg_proof(r) -> list:
    return [r["A"][0], r["A"][1], r["sv"], r["sr"]]


def args_of(p):
    a = p.solidity_args()
    return (a["modelId"], a["triple"], a["score"], a["A"], a["sv"], a["sr"], a["aux"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, default=8)
    ap.add_argument("--json", default="results/onchain_verifier_test_v3.json")
    args = ap.parse_args()

    print("=" * 70)
    print("  ZKKGVerifyV3 test (in-memory EVM, no testnet required)")
    print("=" * 70)

    w3 = build_chain()
    owner, attacker = w3.eth.accounts[0], w3.eth.accounts[1]
    v3, deploy_gas_v3 = deploy(w3, "ZKKGVerifyV3.sol", "ZKKGVerifyV3")
    chain_id = w3.eth.chain_id
    dom = deployment_domain(chain_id, v3.address)
    print(f"\n[deploy] V3 at {v3.address}  chain id {chain_id}  gas={deploy_gas_v3:,}")

    failures: list[str] = []
    checks: dict[str, bool] = {}

    def check(name: str, ok: bool) -> None:
        checks[name] = ok
        print(f"    [{'ok ' if ok else 'FAIL'}] {name}")
        if not ok:
            failures.append(name)

    gx, gy, hx, hy = v3.functions.generators().call()
    print("\n[1] generator parity")
    check("H in contract equals H in python", (hx, hy) == (H_X, H_Y))

    weight_digest = hashlib.sha256(b"pretend-these-are-trained-weights").hexdigest()
    mc = commit_model(weight_digest, MODEL_ID)
    C = list(mc.commitment_xy)
    wd = bytes.fromhex(weight_digest)

    # ---- F. registration and front-running ----
    print("\n[F] registration is bound to the sender")
    reg = registration_proof(mc, dom, owner)
    e_py = hash_registration_challenge(dom, owner, mc.commitment_xy, tuple(reg["A"]),
                                       weight_digest, MODEL_ID)
    e_sol = v3.functions.registrationChallenge(owner, C, reg["A"], wd, MODEL_ID).call()
    check("registration challenge: python == solidity", e_py == e_sol)

    reg_args = (MODEL_ID, C, wd, reg_proof(reg))
    check("front-runner resending the owner's registration reverts",
          reverts(lambda: v3.functions.registerModel(*reg_args).transact({"from": attacker})))
    bad = (MODEL_ID, C, wd, [reg["A"][0], reg["A"][1], (reg["sv"] + 1) % mc_n(), reg["sr"]])
    check("registration with a tampered proof reverts",
          reverts(lambda: v3.functions.registerModel(*bad).transact({"from": owner})))
    other_dom = deployment_domain(chain_id + 1, v3.address)
    reg_other = registration_proof(mc, other_dom, owner)
    check("registration proof made for another chain reverts",
          reverts(lambda: v3.functions.registerModel(
              MODEL_ID, C, wd, reg_proof(reg_other)
          ).transact({"from": owner})))
    check("model is still unregistered after the failed attempts",
          not v3.functions.isRegistered(MODEL_ID).call())

    rcpt = w3.eth.wait_for_transaction_receipt(
        v3.functions.registerModel(*reg_args).transact({"from": owner}))
    register_gas_v3 = rcpt.gasUsed
    cx, cy, stored_owner, _ = v3.functions.modelCommitment(MODEL_ID).call()
    check("owner's own registration succeeds and records the owner",
          rcpt.status == 1 and (cx, cy) == tuple(C) and stored_owner == owner)
    reg2 = registration_proof(mc, dom, owner)
    check("re-registration is rejected",
          reverts(lambda: v3.functions.registerModel(
              MODEL_ID, C, wd, reg_proof(reg2)).transact({"from": owner})))

    # ---- completeness and digest parity ----
    print(f"\n[2] completeness over {args.num} honest proofs")
    rng = np.random.default_rng(2026)
    verify_gas, log_gas, proofs = [], [], []
    for i in range(args.num):
        emb = rng.standard_normal(384).astype("float32")
        triple = (int(rng.integers(0, 14541)), int(rng.integers(0, 237)),
                  int(rng.integers(0, 14541)))
        p = generate_proof(mc, float(rng.uniform(-8, 8)), triple,
                           embedding_vector=emb, domain=dom)
        proofs.append(p)
        if not verify_proof(p):
            failures.append(f"python rejected honest proof {i}")
        e_sol = v3.functions.challenge(C, list(p.announcement_xy),
                                       bytes.fromhex(p.prediction_hash[2:]), MODEL_ID).call()
        if e_sol != hash_challenge(p.commitment_xy, p.announcement_xy,
                                   p.prediction_hash, MODEL_ID, dom):
            failures.append(f"prediction challenge mismatch at {i}")
        call = v3.functions.verifyProof(*args_of(p))
        if not call.call():
            failures.append(f"V3 rejected honest proof {i}")
        verify_gas.append(call.estimate_gas())
        rc = w3.eth.wait_for_transaction_receipt(v3.functions.verifyAndLog(*args_of(p)).transact())
        log_gas.append(rc.gasUsed)
    count = v3.functions.getRecordCount().call()
    check(f"all {args.num} honest proofs verify and are logged", count == args.num and
          not any(f.startswith(("V3 rejected", "python rejected", "prediction challenge"))
                  for f in failures))

    # ---- R. replay ----
    print("\n[R] a proof is bound to one deployment on one chain")
    v3b, _ = deploy(w3, "ZKKGVerifyV3.sol", "ZKKGVerifyV3")
    dom_b = deployment_domain(chain_id, v3b.address)
    rb = registration_proof(mc, dom_b, owner)
    w3.eth.wait_for_transaction_receipt(v3b.functions.registerModel(
        MODEL_ID, C, wd, reg_proof(rb)).transact({"from": owner}))
    p0 = proofs[0]
    check("proof from deployment A is rejected by deployment B (same C registered)",
          reverts(lambda: v3b.functions.verifyAndLog(*args_of(p0)).transact()) or
          not v3b.functions.verifyProof(*args_of(p0)).call())
    pb = generate_proof(mc, 2.0, (4, 5, 6), domain=dom_b)
    check("the same prediction proved for deployment B is accepted by B",
          v3b.functions.verifyProof(*args_of(pb)).call())
    p_chain = generate_proof(mc, 2.0, (4, 5, 6), domain=deployment_domain(chain_id + 1, v3.address))
    check("proof made for another chain id is rejected",
          not v3.functions.verifyProof(*args_of(p_chain)).call())
    p_v2 = generate_proof(mc, 2.0, (4, 5, 6))  # empty domain = the V2 challenge
    check("V2-style proof (no deployment binding) is rejected by V3",
          not v3.functions.verifyProof(*args_of(p_v2)).call())

    # ---- soundness ----
    print("\n[5] the six adversaries against V3 (8 trials each)")
    soundness: dict[str, str] = {}
    trials = 8
    for name, attack in ADVERSARIES.items():
        rejected = 0
        for _ in range(trials):
            emb = rng.standard_normal(384).astype("float32")
            p = generate_proof(mc, 1.5, (7, 8, 9), embedding_vector=emb, domain=dom)
            try:
                if not v3.functions.verifyProof(*args_of(attack(p))).call():
                    rejected += 1
            except Exception:
                rejected += 1
        if name == "A4_commitment_swap":
            # The contract never takes C from the caller, so the swap is inert.
            soundness[name] = f"not caller-supplied, ignored {trials - rejected}/{trials}"
            check(f"{name}: inert on chain", rejected == 0)
        else:
            soundness[name] = f"{rejected}/{trials}"
            check(f"{name}: {rejected}/{trials} rejected", rejected == trials)

    before = v3.functions.getRecordCount().call()
    pa = ADVERSARIES["A1_response_tamper"](generate_proof(mc, 1.0, (1, 1, 1), domain=dom))
    rev = reverts(lambda: v3.functions.verifyAndLog(*args_of(pa)).transact())
    check("invalid proof reverts and leaves no record",
          rev and v3.functions.getRecordCount().call() == before)

    # ---- gas: V1 and V2 on the same chain, same predictions ----
    print("\n[6] gas against V1 and V2 on the same chain")
    v2, deploy_gas_v2 = deploy(w3, "ZKKGVerifyV2.sol", "ZKKGVerifyV2")
    rc2 = w3.eth.wait_for_transaction_receipt(
        v2.functions.registerModel(MODEL_ID, C, wd).transact({"from": owner}))
    register_gas_v2 = rc2.gasUsed
    v1, deploy_gas_v1 = deploy(w3, "ZKKGVerify.sol", "ZKKGVerify")
    v2_gas, v1_gas = [], []
    for p in proofs:
        q = generate_proof(mc, p.score, p.triple, aux=bytes.fromhex(p.aux_digest[2:]))
        v2_gas.append(w3.eth.wait_for_transaction_receipt(
            v2.functions.verifyAndLog(*args_of(q)).transact()).gasUsed)
        cx_, cy_ = q.commitment_xy
        v1_gas.append(w3.eth.wait_for_transaction_receipt(v1.functions.logVerification(
            MODEL_ID, *q.triple, int(round(q.score * 1_000_000)),
            hashlib.sha256(cx_.to_bytes(32, "big") + cy_.to_bytes(32, "big")).digest(), True,
            hashlib.sha256(q.wire_bytes()).digest()).transact()).gasUsed)

    steady = lambda xs: statistics.fmean(xs[1:]) if len(xs) > 1 else float(xs[0])  # noqa: E731
    v1s, v2s, v3s = steady(v1_gas), steady(v2_gas), steady(log_gas)
    print(f"    deploy          V1 {deploy_gas_v1:,}  V2 {deploy_gas_v2:,}  V3 {deploy_gas_v3:,}")
    print(f"    registerModel   V2 {register_gas_v2:,}  V3 {register_gas_v3:,}")
    print(f"    record (steady) V1 {v1s:,.0f}  V2 {v2s:,.0f}  V3 {v3s:,.0f}")
    print(f"    V3 over V1: {v3s - v1s:,.0f} gas ({(v3s - v1s) / v1s * 100:+.2f}%)")
    print(f"    V3 verifyProof (view): {statistics.fmean(verify_gas):,.0f}")

    out = {
        "backend": "eth-tester / py-evm (in-memory)",
        "chain_id": chain_id,
        "num_honest": args.num,
        "records_stored": count,
        "checks": checks,
        "soundness": soundness,
        "gas": {
            "deploy": {"v1": deploy_gas_v1, "v2": deploy_gas_v2, "v3": deploy_gas_v3},
            "register": {"v2": register_gas_v2, "v3": register_gas_v3},
            "record_first": {"v1": v1_gas[0], "v2": v2_gas[0], "v3": log_gas[0]},
            "record_steady": {"v1": v1s, "v2": v2s, "v3": v3s},
            "v3_verify_view_mean": statistics.fmean(verify_gas),
            "v3_over_v1_gas": v3s - v1s,
            "v3_over_v1_pct": (v3s - v1s) / v1s * 100,
        },
        "failures": failures,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n" + "=" * 70)
    if failures:
        print(f"  FAILED -- {len(failures)} problem(s):")
        for f in failures:
            print(f"    - {f}")
        sys.exit(1)
    print(f"  ALL {len(checks)} CHECKS PASSED  ->  {args.json}")
    print("=" * 70)


def mc_n() -> int:
    from src.zkp_module import N
    return N


if __name__ == "__main__":
    main()
