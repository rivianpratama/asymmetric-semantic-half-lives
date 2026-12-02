#!/usr/bin/env python3
"""Async experiment runner for this study (Six-Language AI Relay Decay).

Modes:
  --mode pilot --rail cloud|local [--model ...] [--deepseek-provider sail|deepinfra] [--concurrency 4] [--max-budget-usd 0.10]
  --mode cloud [--models deepseek,gpt6luna] [--deepseek-provider sail|deepinfra] [--concurrency 4] [--max-budget-usd 0.50]
  --mode local --model qwen3-4b|llama-8b [--concurrency 4]

Architecture:
  - Phase 1: All 12-hop relay chains (45 passages x 2 arms x 12 hops = 1,080 calls/model), sequential within chain
    so static RELAY_SYSTEM_PROMPT prefix stays hot in KV cache.
  - Phase 2: All blind fixed-choice quizzes (45 Hop-0 + 540 post-hop = 585 calls/model), batched with static
    QUIZ_SYSTEM_PROMPT prefix and zero hop/arm/source leakage.
  - Mandatory `cost_tracker.py` integration with per-process + global $8.00 caps.
  - Append-only JSONL checkpointing + Windows NTFS atomic-write guard on final/summary writes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cost_tracker import BudgetExceededError, CostTracker  # noqa: E402

from common import (  # noqa: E402
    ARM_ORDER,
    LANGUAGES,
    MODEL_SPECS,
    OPENROUTER_CHAT_URL,
    PILOT_RESULTS_DIR,
    QUIZ_POST_HOPS,
    RESULTS_DIR,
    STUDY_ID,
    TOTAL_HOPS,
    ModelSpec,
    atomic_write_json,
    atomic_write_text,
    build_quiz_messages,
    build_relay_messages,
    build_repair_prompt,
    build_request_payload,
    deterministic_call_seed,
    get_local_base_url,
    get_openrouter_api_key,
    load_dataset,
    parse_quiz_json,
    parse_relay_json,
    score_class_a_tokens,
    score_class_b_caution,
    verify_target_language_utf8,
)

TRANSIENT_HTTP_STATUSES = {408, 429, 500, 502, 503, 504, 520, 522, 524}
MAX_NETWORK_RETRIES = 10


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def load_existing_records(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            cid = rec.get("call_id")
            if cid:
                records[cid] = rec
        except json.JSONDecodeError:
            continue
    return records


def save_records_atomic(path: Path, records: dict[str, dict[str, Any]]) -> None:
    ordered_keys = sorted(records.keys())
    lines = [json.dumps(records[k], ensure_ascii=False) for k in ordered_keys]
    atomic_write_text(path, ("\n".join(lines) + "\n") if lines else "")


def append_record_line(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()


async def post_with_backoff(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    tracker: CostTracker,
    call_id: str,
    is_retry: bool,
    is_local: bool,
) -> tuple[dict[str, Any] | None, int | None, float, str | None]:
    """Send chat completion with exponential backoff + jitter on transient errors. Never silently falls back."""
    rng = random.Random(int(payload.get("seed", 0)) + (101 if is_retry else 0))
    last_err: str | None = None
    last_status: int | None = None

    for attempt in range(MAX_NETWORK_RETRIES):
        tracker.check_budget()
        t0 = time.perf_counter()
        try:
            resp = await client.post(url, headers=headers, json=payload)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            last_status = resp.status_code

            if resp.status_code == 200:
                body = resp.json()
                if "error" in body and body["error"]:
                    err_obj = body["error"]
                    err_msg = str(err_obj)
                    code = err_obj.get("code") if isinstance(err_obj, dict) else None
                    if (
                        code in TRANSIENT_HTTP_STATUSES
                        or "rate" in err_msg.lower()
                        or "overloaded" in err_msg.lower()
                        or "timeout" in err_msg.lower()
                    ):
                        last_err = f"body_transient_error:{err_msg[:300]}"
                    else:
                        return None, 200, elapsed_ms, f"body_error:{err_msg[:400]}"
                else:
                    tracker.record_response(
                        body,
                        model=payload["model"],
                        call_id=call_id,
                        latency_ms=elapsed_ms,
                        is_retry=is_retry or (attempt > 0),
                        provider_override="local" if is_local else None,
                    )
                    return body, 200, elapsed_ms, None

            elif resp.status_code in TRANSIENT_HTTP_STATUSES:
                last_err = f"http_{resp.status_code}:{resp.text[:300]}"
            else:
                return None, resp.status_code, elapsed_ms, f"http_{resp.status_code}:{resp.text[:500]}"

        except (httpx.TimeoutException, httpx.TransportError) as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            last_err = f"network_error:{type(exc).__name__}:{exc}"

        if attempt < MAX_NETWORK_RETRIES - 1:
            delay = min(45.0, (1.5 * (2**attempt)) + rng.uniform(0.2, 1.0))
            await asyncio.sleep(delay)

    return None, last_status, 0.0, last_err or "exhausted_retries"


async def execute_call_with_repair(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    spec: ModelSpec,
    messages: list[dict[str, str]],
    call_kind: str,
    passage_id: str,
    arm: str,
    hop: int,
    call_id: str,
    tracker: CostTracker,
    deepseek_provider: str | None,
    loaded_local_model_id: str | None,
) -> dict[str, Any]:
    """Run 1 API/local call with max 1 JSON-repair retry on malformed output."""
    call_seed = deterministic_call_seed(passage_id, arm, call_kind, hop, retry_idx=0)
    payload = build_request_payload(
        spec=spec,
        messages=messages,
        call_kind=call_kind,
        call_seed=call_seed,
        deepseek_provider=deepseek_provider if spec.key == "deepseek" else None,
        loaded_local_model_id=loaded_local_model_id,
    )
    body, http_status, latency_ms, api_err = await post_with_backoff(
        client=client,
        url=url,
        headers=headers,
        payload=payload,
        tracker=tracker,
        call_id=call_id,
        is_retry=False,
        is_local=(spec.rail == "local"),
    )

    raw_content: str | None = None
    finish_reason: str | None = None
    provider_used: str | None = None
    usage: dict[str, Any] = {}
    parse_ok = False
    parsed_val: str | None = None
    parse_err: str | None = api_err
    used_repair_retry = False

    def _parse(content: str | None) -> tuple[bool, str | None, str | None]:
        if call_kind == "relay":
            return parse_relay_json(content)
        return parse_quiz_json(content)

    if body is not None:
        choice_obj = (body.get("choices") or [{}])[0]
        raw_content = (choice_obj.get("message") or {}).get("content")
        finish_reason = choice_obj.get("finish_reason")
        provider_used = str(body.get("provider") or ("local" if spec.rail == "local" else "unknown"))
        usage = body.get("usage") or {}
        parse_ok, parsed_val, parse_err = _parse(raw_content)

        # Max 1 repair retry on parse failure (never on HTTP 400)
        if not parse_ok:
            used_repair_retry = True
            repair_messages = [
                *messages,
                {"role": "assistant", "content": raw_content or ""},
                {"role": "user", "content": build_repair_prompt(call_kind)},
            ]
            repair_seed = deterministic_call_seed(passage_id, arm, call_kind, hop, retry_idx=1)
            repair_payload = build_request_payload(
                spec=spec,
                messages=repair_messages,
                call_kind=call_kind,
                call_seed=repair_seed,
                deepseek_provider=deepseek_provider if spec.key == "deepseek" else None,
                loaded_local_model_id=loaded_local_model_id,
            )
            r_body, r_status, r_lat, r_err = await post_with_backoff(
                client=client,
                url=url,
                headers=headers,
                payload=repair_payload,
                tracker=tracker,
                call_id=f"{call_id}__repair",
                is_retry=True,
                is_local=(spec.rail == "local"),
            )
            latency_ms += r_lat
            if r_body is not None:
                http_status = r_status
                r_choice = (r_body.get("choices") or [{}])[0]
                raw_content = (r_choice.get("message") or {}).get("content")
                finish_reason = r_choice.get("finish_reason")
                provider_used = str(r_body.get("provider") or provider_used)
                usage = r_body.get("usage") or usage
                parse_ok, parsed_val, parse_err = _parse(raw_content)
            else:
                parse_err = f"{parse_err} | repair_failed:{r_err}"

    reasoning_tokens = int(
        (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
    )
    return {
        "http_status": http_status,
        "latency_ms": round(latency_ms, 1),
        "provider_used": provider_used,
        "finish_reason": finish_reason,
        "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
        "reasoning_tokens": reasoning_tokens,
        "parse_ok": parse_ok,
        "parsed_val": parsed_val,
        "parse_error": parse_err,
        "used_repair_retry": used_repair_retry,
        "raw_content": raw_content,
    }


async def run_relay_chain(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    spec: ModelSpec,
    passage: dict[str, Any],
    arm: str,
    records: dict[str, dict[str, Any]],
    io_lock: asyncio.Lock,
    out_path: Path,
    tracker: CostTracker,
    deepseek_provider: str | None,
    loaded_local_model_id: str | None,
    progress_state: dict[str, int],
) -> None:
    """Execute Hops 1..12 sequentially for one (passage, arm) pair with full resume support."""
    pid = passage["passage_id"]
    is_control = arm == "control_en"
    current_text = passage["source_text"]

    for hop in range(1, TOTAL_HOPS + 1):
        call_id = f"{pid}__{arm}__relay__h{hop:02d}"
        target_lang = "English" if is_control else passage["hop_schedule"][hop - 1]["target_language"]
        direction = "en_to_en" if is_control else passage["hop_schedule"][hop - 1]["direction"]

        # Resume check: reuse completed hop cleanly
        existing = records.get(call_id)
        if existing is not None and existing.get("http_status") == 200 and existing.get("output_text"):
            current_text = existing["output_text"]
            continue

        messages = build_relay_messages(current_text, target_lang, is_control=is_control)
        res = await execute_call_with_repair(
            client=client,
            url=url,
            headers=headers,
            spec=spec,
            messages=messages,
            call_kind="relay",
            passage_id=pid,
            arm=arm,
            hop=hop,
            call_id=call_id,
            tracker=tracker,
            deepseek_provider=deepseek_provider,
            loaded_local_model_id=loaded_local_model_id,
        )

        fallback_carried = False
        if res["parse_ok"] and res["parsed_val"]:
            out_text = res["parsed_val"]
        else:
            out_text = current_text
            fallback_carried = True

        utf8_ok, utf8_detail = verify_target_language_utf8(out_text, target_lang)

        # Secondary deterministic audits on even English checkpoints
        class_a_audit = None
        class_b_audit = None
        if hop % 2 == 0:
            if passage["text_class"] == "A_tech":
                class_a_audit = score_class_a_tokens(out_text, passage["expected_tokens"])
            elif passage["text_class"] == "B_caution":
                class_b_audit = score_class_b_caution(out_text, passage["hop0_caution_baseline"])

        rec: dict[str, Any] = {
            "timestamp": _now_iso(),
            "call_id": call_id,
            "call_kind": "relay",
            "model_key": spec.key,
            "model_id": loaded_local_model_id if spec.rail == "local" else spec.model_id,
            "passage_id": pid,
            "passage_index": passage["passage_index"],
            "text_class": passage["text_class"],
            "arm": arm,
            "hop": hop,
            "direction": direction,
            "target_language": target_lang,
            "http_status": res["http_status"],
            "provider_used": res["provider_used"],
            "finish_reason": res["finish_reason"],
            "latency_ms": res["latency_ms"],
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "reasoning_tokens": res["reasoning_tokens"],
            "parse_ok": res["parse_ok"],
            "parse_error": res["parse_error"],
            "used_repair_retry": res["used_repair_retry"],
            "fallback_carried_prev": fallback_carried,
            "output_text": out_text,
            "output_word_count": len(out_text.split()),
            "utf8_ok": utf8_ok,
            "utf8_detail": utf8_detail,
            "class_a_token_audit": class_a_audit,
            "class_b_caution_audit": class_b_audit,
        }

        current_text = out_text
        async with io_lock:
            records[call_id] = rec
            append_record_line(out_path, rec)
            progress_state["done"] += 1
            if progress_state["done"] % 40 == 0 or progress_state["done"] == progress_state["total"]:
                print(
                    f"[{spec.key}] {progress_state['done']}/{progress_state['total']} calls | "
                    f"cost=${tracker.effective_cost_usd:.4f} | "
                    f"last={call_id} ({target_lang}, ok={res['parse_ok']})",
                    flush=True,
                )


async def run_quiz_call(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    spec: ModelSpec,
    passage: dict[str, Any],
    arm: str,
    hop: int,
    message_text: str,
    records: dict[str, dict[str, Any]],
    io_lock: asyncio.Lock,
    out_path: Path,
    tracker: CostTracker,
    deepseek_provider: str | None,
    loaded_local_model_id: str | None,
    progress_state: dict[str, int],
) -> None:
    """Execute one blind fixed-choice comprehension quiz (model sees ONLY message_text + question + A/B/C/D)."""
    pid = passage["passage_id"]
    call_id = f"{pid}__{arm}__quiz__h{hop:02d}"

    existing = records.get(call_id)
    if existing is not None and existing.get("http_status") == 200 and (
        existing.get("parse_ok") or existing.get("used_repair_retry")
    ):
        return

    messages = build_quiz_messages(message_text, passage["quiz_question"], passage["choices"])
    res = await execute_call_with_repair(
        client=client,
        url=url,
        headers=headers,
        spec=spec,
        messages=messages,
        call_kind="quiz",
        passage_id=pid,
        arm=arm,
        hop=hop,
        call_id=call_id,
        tracker=tracker,
        deepseek_provider=deepseek_provider,
        loaded_local_model_id=loaded_local_model_id,
    )

    correct_letter = passage["correct_letter"]
    trap_letter = passage["literal_or_overconfident_trap_letter"]
    choice = res["parsed_val"] if res["parse_ok"] else None

    if res["parse_ok"] and choice is not None:
        is_correct_pp: int | None = 1 if choice == correct_letter else 0
        score_itt = 1.0 if choice == correct_letter else 0.0
        selected_trap = choice == trap_letter
    else:
        is_correct_pp = None
        score_itt = 0.25  # Pre-registered ITT 4-choice chance floor
        selected_trap = False

    rec: dict[str, Any] = {
        "timestamp": _now_iso(),
        "call_id": call_id,
        "call_kind": "quiz",
        "model_key": spec.key,
        "model_id": loaded_local_model_id if spec.rail == "local" else spec.model_id,
        "passage_id": pid,
        "passage_index": passage["passage_index"],
        "text_class": passage["text_class"],
        "arm": arm,
        "hop": hop,
        "http_status": res["http_status"],
        "provider_used": res["provider_used"],
        "finish_reason": res["finish_reason"],
        "latency_ms": res["latency_ms"],
        "prompt_tokens": res["prompt_tokens"],
        "completion_tokens": res["completion_tokens"],
        "reasoning_tokens": res["reasoning_tokens"],
        "parse_ok": res["parse_ok"],
        "parse_error": res["parse_error"],
        "used_repair_retry": res["used_repair_retry"],
        "parsed_choice": choice,
        "correct_letter": correct_letter,
        "trap_letter": trap_letter,
        "is_correct_pp": is_correct_pp,
        "score_itt": score_itt,
        "selected_trap": selected_trap,
        "raw_content": res["raw_content"],
    }

    async with io_lock:
        records[call_id] = rec
        append_record_line(out_path, rec)
        progress_state["done"] += 1
        if progress_state["done"] % 40 == 0 or progress_state["done"] == progress_state["total"]:
            print(
                f"[{spec.key}] {progress_state['done']}/{progress_state['total']} calls | "
                f"cost=${tracker.effective_cost_usd:.4f} | "
                f"last={call_id} (choice={choice}/{correct_letter})",
                flush=True,
            )


async def detect_local_model(client: httpx.AsyncClient, spec: ModelSpec) -> str:
    base_url = get_local_base_url()
    resp = await client.get(f"{base_url}/models")
    if resp.status_code != 200:
        raise RuntimeError(f"Local llama-server /models returned HTTP {resp.status_code}: {resp.text[:300]}")
    ids = [m.get("id", "") for m in resp.json().get("data", [])]
    if not ids:
        return spec.model_id
    loaded_lower = " ".join(ids).lower()
    missing = [tok for tok in spec.expected_local_tokens if tok not in loaded_lower]
    if missing:
        raise RuntimeError(
            f"Loaded local model {ids} does not match expected '{spec.key}' (missing tokens: {missing})"
        )
    return ids[0]


async def run_for_model(
    spec: ModelSpec,
    passages: list[dict[str, Any]],
    out_dir: Path,
    process_tag: str,
    concurrency: int,
    max_budget_usd: float | None,
    deepseek_provider: str | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    is_local = spec.rail == "local"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / spec.output_filename
    records = load_existing_records(out_path)

    tracker = CostTracker(
        study_id=STUDY_ID,
        process_tag=process_tag,
        results_dir=out_dir,
        max_budget_usd=None if is_local else max_budget_usd,
        is_local=is_local,
        flush_every=10,
    )

    if is_local:
        url = f"{get_local_base_url()}/chat/completions"
        headers = {"Content-Type": "application/json"}
    else:
        api_key = get_openrouter_api_key()
        url = OPENROUTER_CHAT_URL
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/asymmetric-semantic-half-lives-six-language-relay",
            "X-Title": "this study Six-Language Relay Decay",
        }

    total_expected = len(passages) * (2 * TOTAL_HOPS + 1 + 2 * len(QUIZ_POST_HOPS))
    already_done = sum(
        1
        for cid, rec in records.items()
        if rec.get("http_status") == 200
        and (
            (rec.get("call_kind") == "relay" and rec.get("output_text"))
            or (rec.get("call_kind") == "quiz" and (rec.get("parse_ok") or rec.get("used_repair_retry")))
        )
    )
    progress_state = {"done": already_done, "total": total_expected}
    print(
        f"\n=== START {spec.display_name} ({process_tag}) | passages={len(passages)} | "
        f"resume={already_done}/{total_expected} | concurrency={concurrency} | out={out_path} ===",
        flush=True,
    )

    timeout = httpx.Timeout(connect=20.0, read=180.0, write=30.0, pool=60.0)
    limits = httpx.Limits(max_connections=max(8, concurrency * 2), max_keepalive_connections=max(4, concurrency))
    io_lock = asyncio.Lock()
    sem = asyncio.Semaphore(concurrency)

    try:
        async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
            loaded_local_id = await detect_local_model(client, spec) if is_local else None
            if loaded_local_id:
                print(f"[{spec.key}] Verified local model: {loaded_local_id}", flush=True)

            # ---------------------------------------------------------------
            # Phase 1: Relay Chains (sequential within each (passage, arm))
            # ---------------------------------------------------------------
            async def _chain_worker(p: dict[str, Any], arm: str) -> None:
                async with sem:
                    await run_relay_chain(
                        client=client,
                        url=url,
                        headers=headers,
                        spec=spec,
                        passage=p,
                        arm=arm,
                        records=records,
                        io_lock=io_lock,
                        out_path=out_path,
                        tracker=tracker,
                        deepseek_provider=deepseek_provider,
                        loaded_local_model_id=loaded_local_id,
                        progress_state=progress_state,
                    )

            chain_tasks = [
                asyncio.create_task(_chain_worker(p, arm))
                for p in passages
                for arm in ARM_ORDER
            ]
            await asyncio.gather(*chain_tasks)

            # ---------------------------------------------------------------
            # Phase 2: Blind Fixed-Choice Quizzes (Hop 0 + even hops 2..12)
            # ---------------------------------------------------------------
            async def _quiz_passage_worker(p: dict[str, Any]) -> None:
                async with sem:
                    # Hop 0 shared source quiz
                    await run_quiz_call(
                        client=client,
                        url=url,
                        headers=headers,
                        spec=spec,
                        passage=p,
                        arm="shared",
                        hop=0,
                        message_text=p["source_text"],
                        records=records,
                        io_lock=io_lock,
                        out_path=out_path,
                        tracker=tracker,
                        deepseek_provider=deepseek_provider,
                        loaded_local_model_id=loaded_local_id,
                        progress_state=progress_state,
                    )
                    # Post-hop even quizzes for both arms
                    for arm in ARM_ORDER:
                        for h in QUIZ_POST_HOPS:
                            relay_cid = f"{p['passage_id']}__{arm}__relay__h{h:02d}"
                            relay_rec = records.get(relay_cid)
                            msg_text = relay_rec["output_text"] if relay_rec else p["source_text"]
                            await run_quiz_call(
                                client=client,
                                url=url,
                                headers=headers,
                                spec=spec,
                                passage=p,
                                arm=arm,
                                hop=h,
                                message_text=msg_text,
                                records=records,
                                io_lock=io_lock,
                                out_path=out_path,
                                tracker=tracker,
                                deepseek_provider=deepseek_provider,
                                loaded_local_model_id=loaded_local_id,
                                progress_state=progress_state,
                            )

            quiz_tasks = [asyncio.create_task(_quiz_passage_worker(p)) for p in passages]
            await asyncio.gather(*quiz_tasks)

    finally:
        # Final atomic deduplicated checkpoint rewrite (NTFS-safe)
        save_records_atomic(out_path, records)
        cost_summary = tracker.finalize()

    print(
        f"=== DONE {spec.display_name} | records={len(records)}/{total_expected} | "
        f"api_cost=${cost_summary['effective_cost_usd']:.5f} | "
        f"cache_hit={cost_summary['cache_hit_rate']*100:.1f}% | "
        f"reasoning_tok={cost_summary['reasoning_tokens']} ===",
        flush=True,
    )
    return records, cost_summary


def evaluate_pilot_gate(
    per_model_records: dict[str, dict[str, dict[str, Any]]],
    per_model_costs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate all 4 pre-registered Pilot Gate assertions from PLAN.md Section 7."""
    all_recs = [r for recs in per_model_records.values() for r in recs.values()]
    total_calls = len(all_recs)
    parse_failures = sum(1 for r in all_recs if not r.get("parse_ok"))
    parse_error_rate = (parse_failures / total_calls) if total_calls else 1.0

    # Gate 1: Parse error < 2% + valid UTF-8 scripts across all 6 target languages on odd hops
    odd_relay = [
        r for r in all_recs if r.get("call_kind") == "relay" and r.get("arm") == "relay_6lang" and r.get("hop", 0) % 2 == 1
    ]
    lang_utf8_pass: dict[str, dict[str, int]] = {}
    for lang in LANGUAGES:
        subset = [r for r in odd_relay if r.get("target_language") == lang]
        lang_utf8_pass[lang] = {
            "total": len(subset),
            "utf8_ok": sum(1 for r in subset if r.get("utf8_ok")),
        }
    all_6_langs_ok = all(v["total"] > 0 and v["utf8_ok"] == v["total"] for v in lang_utf8_pass.values())
    gate1_ok = (parse_error_rate < 0.02) and all_6_langs_ok

    # Gate 2: Hop-0 blind quiz accuracy >= 85% overall AND 100% on Class A
    hop0_quizzes = [r for r in all_recs if r.get("call_kind") == "quiz" and r.get("hop") == 0]
    hop0_acc = (sum(r["score_itt"] for r in hop0_quizzes) / len(hop0_quizzes)) if hop0_quizzes else 0.0
    hop0_a = [r for r in hop0_quizzes if r.get("text_class") == "A_tech"]
    hop0_b = [r for r in hop0_quizzes if r.get("text_class") == "B_caution"]
    hop0_c = [r for r in hop0_quizzes if r.get("text_class") == "C_irony"]
    hop0_a_acc = (sum(r["score_itt"] for r in hop0_a) / len(hop0_a)) if hop0_a else 0.0
    hop0_b_acc = (sum(r["score_itt"] for r in hop0_b) / len(hop0_b)) if hop0_b else 0.0
    hop0_c_acc = (sum(r["score_itt"] for r in hop0_c) / len(hop0_c)) if hop0_c else 0.0
    gate2_ok = (hop0_acc >= 0.85) and (hop0_a_acc >= 0.999)

    # Gate 3: Zero reasoning tokens on DeepSeek + zero HTTP 400 parameter errors
    http_400_count = sum(1 for r in all_recs if r.get("http_status") == 400)
    ds_recs = list(per_model_records.get("deepseek", {}).values())
    ds_reas_tokens = sum(int(r.get("reasoning_tokens", 0) or 0) for r in ds_recs)
    gate3_ok = (http_400_count == 0) and (ds_reas_tokens == 0)

    # Gate 4: EN->EN control retains non-trivial English text through Hop 12
    ctrl_h12 = [
        r for r in all_recs if r.get("call_kind") == "relay" and r.get("arm") == "control_en" and r.get("hop") == 12
    ]
    ctrl_ok_count = sum(
        1 for r in ctrl_h12 if r.get("utf8_ok") and int(r.get("output_word_count", 0)) >= 20
    )
    gate4_ok = len(ctrl_h12) > 0 and (ctrl_ok_count == len(ctrl_h12))

    # Quick directional signal preview at Hop 12
    h12_summary: dict[str, dict[str, float]] = {}
    for mkey, recs in per_model_records.items():
        h12_summary[mkey] = {}
        for arm in ARM_ORDER:
            for cls in ("A_tech", "B_caution", "C_irony"):
                sub = [
                    r for r in recs.values()
                    if r.get("call_kind") == "quiz" and r.get("arm") == arm and r.get("hop") == 12 and r.get("text_class") == cls
                ]
                h12_summary[mkey][f"{arm}__{cls}"] = round(
                    sum(r["score_itt"] for r in sub) / len(sub), 3
                ) if sub else 0.0

    report = {
        "all_gates_passed": bool(gate1_ok and gate2_ok and gate3_ok and gate4_ok),
        "total_calls": total_calls,
        "total_pilot_cost_usd": round(
            sum(float(c.get("effective_cost_usd", 0.0)) for c in per_model_costs.values()), 6
        ),
        "gate1_parse_and_utf8": {
            "passed": gate1_ok,
            "parse_failures": parse_failures,
            "parse_error_rate": round(parse_error_rate, 5),
            "all_6_languages_utf8_ok": all_6_langs_ok,
            "by_language": lang_utf8_pass,
        },
        "gate2_hop0_floor": {
            "passed": gate2_ok,
            "overall_acc": round(hop0_acc, 4),
            "class_A_acc": round(hop0_a_acc, 4),
            "class_B_acc": round(hop0_b_acc, 4),
            "class_C_acc": round(hop0_c_acc, 4),
        },
        "gate3_zero_reasoning_and_http400": {
            "passed": gate3_ok,
            "deepseek_reasoning_tokens": ds_reas_tokens,
            "http_400_count": http_400_count,
        },
        "gate4_control_h12_integrity": {
            "passed": gate4_ok,
            "control_h12_total": len(ctrl_h12),
            "control_h12_valid_english": ctrl_ok_count,
            "min_word_count": min((int(r.get("output_word_count", 0)) for r in ctrl_h12), default=0),
        },
        "hop12_preview": h12_summary,
        "cost_by_model": per_model_costs,
    }
    return report


async def async_main(args: argparse.Namespace) -> int:
    ds = load_dataset()
    all_passages = ds["passages"]

    if args.mode == "pilot":
        pilot_ids = set(ds["pilot_passage_ids"])
        passages = [p for p in all_passages if p["passage_id"] in pilot_ids]
        out_dir = PILOT_RESULTS_DIR
        budget = args.max_budget_usd if args.max_budget_usd is not None else 0.10
        if args.rail == "cloud":
            model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
        else:
            model_keys = [args.model or "qwen3-4b"]

        per_model_records: dict[str, dict[str, dict[str, Any]]] = {}
        per_model_costs: dict[str, dict[str, Any]] = {}
        for mkey in model_keys:
            spec = MODEL_SPECS[mkey]
            # Split pilot budget cleanly or share cap per model
            per_model_cap = budget / max(1, len(model_keys)) if spec.rail == "cloud" else None
            recs, cost = await run_for_model(
                spec=spec,
                passages=passages,
                out_dir=out_dir,
                process_tag=f"pilot_{mkey}" if args.rail == "local" else f"pilot_cloud_{mkey}",
                concurrency=args.concurrency,
                max_budget_usd=per_model_cap,
                deepseek_provider=args.deepseek_provider,
            )
            per_model_records[mkey] = recs
            per_model_costs[mkey] = cost

        gate_report = evaluate_pilot_gate(per_model_records, per_model_costs)
        gate_path = out_dir / f"pilot_gate_{args.rail}.json"
        atomic_write_json(gate_path, gate_report)
        print("\n=== PILOT GATE REPORT ===")
        print(json.dumps(gate_report, indent=2, ensure_ascii=False))
        return 0 if gate_report["all_gates_passed"] else 1

    if args.mode == "cloud":
        model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
        budget = args.max_budget_usd if args.max_budget_usd is not None else 0.50
        # Give each cloud model its budget share (or full cap if running 1 model)
        per_model_cap = budget / max(1, len(model_keys))
        for mkey in model_keys:
            spec = MODEL_SPECS[mkey]
            if spec.rail != "cloud":
                raise ValueError(f"Model '{mkey}' is not a cloud model.")
            await run_for_model(
                spec=spec,
                passages=all_passages,
                out_dir=RESULTS_DIR,
                process_tag=spec.process_tag,
                concurrency=args.concurrency,
                max_budget_usd=per_model_cap,
                deepseek_provider=args.deepseek_provider,
            )
        return 0

    if args.mode == "local":
        if not args.model:
            raise ValueError("--mode local requires --model qwen3-4b|llama-8b")
        spec = MODEL_SPECS[args.model]
        if spec.rail != "local":
            raise ValueError(f"Model '{args.model}' is not a local model.")
        await run_for_model(
            spec=spec,
            passages=all_passages,
            out_dir=RESULTS_DIR,
            process_tag=spec.process_tag,
            concurrency=args.concurrency,
            max_budget_usd=None,
            deepseek_provider=None,
        )
        return 0

    raise ValueError(f"Unsupported mode: {args.mode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="this study Six-Language AI Relay Runner.")
    parser.add_argument("--mode", choices=["pilot", "cloud", "local"], required=True)
    parser.add_argument("--rail", choices=["cloud", "local"], default="cloud")
    parser.add_argument("--models", default="deepseek,gpt6luna", help="Comma-separated cloud model keys.")
    parser.add_argument("--model", choices=["qwen3-4b", "llama-8b"], default=None, help="Local model key.")
    parser.add_argument("--deepseek-provider", choices=["sail", "deepinfra"], default="sail")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-budget-usd", type=float, default=None)
    args = parser.parse_args()
    try:
        raise SystemExit(asyncio.run(async_main(args)))
    except BudgetExceededError as exc:
        print(f"HARD BUDGET CAP TRIGGERED: {exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
