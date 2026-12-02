#!/usr/bin/env python3
"""Live preflight probe for this study (Six-Language AI Relay Decay).

Verifies:
  - OpenRouter ultra-cheap endpoints (DeepSeek sail-research/fp4 or deepinfra/fp8/flex; GPT 6 Luna openai/flex)
  - Zero HTTP 400 parameter rejections (especially zero temperature/top_p on GPT 6 Luna)
  - `reasoning_tokens == 0` on DeepSeek V4.1 Flash 1017
  - Valid JSON (`{"text": ...}` and `{"choice": "A|B|C|D"}`) with zero length clipping (`finish_reason != "length"`)
  - Valid UTF-8 non-English scripts across ALL 6 target languages (Indonesian, Arabic, Japanese, Yoruba, Spanish, Mandarin Chinese)
  - Mandatory `cost_tracker.py` logging & hard budget cap enforcement
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cost_tracker import BudgetExceededError, CostTracker  # noqa: E402

from common import (  # noqa: E402
    LANGUAGES,
    MODEL_SPECS,
    OPENROUTER_CHAT_URL,
    RESULTS_DIR,
    SEED,
    STUDY_ID,
    ModelSpec,
    atomic_write_json,
    build_quiz_messages,
    build_relay_messages,
    build_request_payload,
    get_local_base_url,
    get_openrouter_api_key,
    load_dataset,
    parse_quiz_json,
    parse_relay_json,
    verify_target_language_utf8,
)


async def _probe_call(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    spec: ModelSpec,
    messages: list[dict[str, str]],
    call_kind: str,
    target_language: str,
    call_seed: int,
    tracker: CostTracker,
    call_id: str,
    expected_choice: str | None = None,
    deepseek_provider: str | None = None,
    loaded_local_model_id: str | None = None,
) -> tuple[bool, dict[str, Any]]:
    tracker.check_budget()
    payload = build_request_payload(
        spec=spec,
        messages=messages,
        call_kind=call_kind,
        call_seed=call_seed,
        deepseek_provider=deepseek_provider if spec.key == "deepseek" else None,
        loaded_local_model_id=loaded_local_model_id,
    )
    t0 = time.perf_counter()
    resp = await client.post(url, headers=headers, json=payload)
    elapsed = time.perf_counter() - t0

    info: dict[str, Any] = {
        "call_id": call_id,
        "model_key": spec.key,
        "model_id": payload["model"],
        "call_kind": call_kind,
        "target_language": target_language,
        "http_status": resp.status_code,
        "elapsed_s": round(elapsed, 2),
    }

    if resp.status_code != 200:
        info["error"] = resp.text[:600]
        return False, info

    body = resp.json()
    if "error" in body and body["error"]:
        info["error"] = body["error"]
        return False, info

    tracker.record_response(
        body,
        model=payload["model"],
        call_id=call_id,
        latency_ms=elapsed * 1000.0,
        provider_override="local" if spec.rail == "local" else None,
    )

    choice_obj = (body.get("choices") or [{}])[0]
    content = (choice_obj.get("message") or {}).get("content")
    finish_reason = choice_obj.get("finish_reason")
    usage = body.get("usage") or {}
    provider_used = body.get("provider") or ("local" if spec.rail == "local" else "unknown")
    reasoning_tokens = int(
        (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
    )

    if call_kind == "relay":
        parse_ok, parsed_val, parse_err = parse_relay_json(content)
        utf8_ok, utf8_detail = (
            verify_target_language_utf8(parsed_val, target_language)
            if parse_ok and parsed_val
            else (False, "parse_failed")
        )
        passed = parse_ok and utf8_ok and (finish_reason != "length")
        info.update(
            {
                "parse_ok": parse_ok,
                "parse_error": parse_err,
                "utf8_ok": utf8_ok,
                "utf8_detail": utf8_detail,
                "preview": (parsed_val or content or "")[:120],
            }
        )
    else:
        parse_ok, parsed_val, parse_err = parse_quiz_json(content)
        passed = parse_ok and (finish_reason != "length")
        info.update(
            {
                "parse_ok": parse_ok,
                "parse_error": parse_err,
                "parsed_choice": parsed_val,
                "expected_choice": expected_choice,
                "quiz_correct": (parsed_val == expected_choice),
            }
        )

    info.update(
        {
            "provider_used": provider_used,
            "finish_reason": finish_reason,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": reasoning_tokens,
            "cost_usd": usage.get("cost"),
        }
    )

    if finish_reason == "length":
        info["warning"] = "finish_reason == 'length' (JSON clipped)"
    if spec.key in ("deepseek", "cloud-qwen35-9b", "cloud-qwen37-flash") and reasoning_tokens != 0:
        passed = False
        info["warning"] = f"{spec.key} non-zero reasoning_tokens={reasoning_tokens}"

    info["passed"] = passed
    return passed, info


async def probe_cloud(
    client: httpx.AsyncClient,
    tracker: CostTracker,
    deepseek_provider: str,
    model_keys: list[str],
) -> tuple[bool, list[dict[str, Any]]]:
    api_key = get_openrouter_api_key()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/asymmetric-semantic-half-lives-six-language-relay",
        "X-Title": "this study Six-Language Relay Probe",
    }
    ds = load_dataset()
    p_tech = ds["passages"][0]
    p_irony = ds["passages"][30]

    results: list[dict[str, Any]] = []
    all_ok = True

    for model_key in model_keys:
        spec = MODEL_SPECS[model_key]
        # Verify ALL 6 non-English languages on DeepSeek and 2 representative scripts (Arabic, Yoruba) + quiz on Luna
        # Wait: plan says verify valid JSON across all 6 target languages! Let's probe ALL 6 languages on BOTH cloud models!
        # 6 relay + 1 quiz = 7 calls/model = 14 calls total (~$0.002 total!).
        for idx, lang in enumerate(LANGUAGES):
            msgs = build_relay_messages(p_tech["source_text"], lang, is_control=False)
            cid = f"probe_{model_key}_relay_{lang.lower().replace(' ', '_')}"
            ok, info = await _probe_call(
                client=client,
                url=OPENROUTER_CHAT_URL,
                headers=headers,
                spec=spec,
                messages=msgs,
                call_kind="relay",
                target_language=lang,
                call_seed=SEED + 100 + idx,
                tracker=tracker,
                call_id=cid,
                deepseek_provider=deepseek_provider if model_key == "deepseek" else None,
            )
            results.append(info)
            status_tag = "PASS" if ok else "FAIL"
            print(
                f"[{status_tag}] {model_key:8s} | relay -> {lang:16s} | "
                f"http={info['http_status']} finish={info.get('finish_reason')} "
                f"out={info.get('completion_tokens')} reas={info.get('reasoning_tokens')} "
                f"utf8={info.get('utf8_detail')} prov={info.get('provider_used')}"
            )
            if not ok:
                print("   DETAIL:", json.dumps(info, ensure_ascii=False))
                all_ok = False

        # Quiz probe on Class C irony passage
        q_msgs = build_quiz_messages(
            p_irony["source_text"], p_irony["quiz_question"], p_irony["choices"]
        )
        ok, info = await _probe_call(
            client=client,
            url=OPENROUTER_CHAT_URL,
            headers=headers,
            spec=spec,
            messages=q_msgs,
            call_kind="quiz",
            target_language="English",
            call_seed=SEED + 200,
            tracker=tracker,
            call_id=f"probe_{model_key}_quiz_irony",
            expected_choice=p_irony["correct_letter"],
            deepseek_provider=deepseek_provider if model_key == "deepseek" else None,
        )
        results.append(info)
        status_tag = "PASS" if ok else "FAIL"
        print(
            f"[{status_tag}] {model_key:8s} | quiz  -> Class C irony    | "
            f"choice={info.get('parsed_choice')} (exp={info.get('expected_choice')}) "
            f"out={info.get('completion_tokens')} reas={info.get('reasoning_tokens')} prov={info.get('provider_used')}"
        )
        if not ok:
            print("   DETAIL:", json.dumps(info, ensure_ascii=False))
            all_ok = False

    return all_ok, results


async def probe_local(
    client: httpx.AsyncClient,
    expected_model_key: str | None,
    tracker: CostTracker,
) -> tuple[bool, list[dict[str, Any]]]:
    base_url = get_local_base_url()
    models_url = f"{base_url}/models"
    chat_url = f"{base_url}/chat/completions"

    try:
        m_resp = await client.get(models_url)
    except Exception as exc:
        return False, [{"error": f"Cannot reach local llama-server at {models_url}: {exc}", "passed": False}]

    if m_resp.status_code != 200:
        return False, [{"error": f"GET {models_url} HTTP {m_resp.status_code}", "passed": False}]

    loaded_ids = [m.get("id", "") for m in m_resp.json().get("data", [])]
    spec_key = expected_model_key or "qwen3-4b"
    spec = MODEL_SPECS[spec_key]
    loaded_id = loaded_ids[0] if loaded_ids else spec.model_id

    ds = load_dataset()
    p_tech = ds["passages"][0]
    p_irony = ds["passages"][30]
    results: list[dict[str, Any]] = []
    all_ok = True

    for idx, lang in enumerate(LANGUAGES):
        msgs = build_relay_messages(p_tech["source_text"], lang, is_control=False)
        ok, info = await _probe_call(
            client=client,
            url=chat_url,
            headers={"Content-Type": "application/json"},
            spec=spec,
            messages=msgs,
            call_kind="relay",
            target_language=lang,
            call_seed=SEED + 100 + idx,
            tracker=tracker,
            call_id=f"probe_local_{spec_key}_relay_{lang.lower().replace(' ', '_')}",
            loaded_local_model_id=loaded_id,
        )
        results.append(info)
        print(f"[{'PASS' if ok else 'FAIL'}] local:{loaded_id} | relay -> {lang:16s} | utf8={info.get('utf8_detail')}")
        if not ok:
            all_ok = False

    q_msgs = build_quiz_messages(p_irony["source_text"], p_irony["quiz_question"], p_irony["choices"])
    ok, info = await _probe_call(
        client=client,
        url=chat_url,
        headers={"Content-Type": "application/json"},
        spec=spec,
        messages=q_msgs,
        call_kind="quiz",
        target_language="English",
        call_seed=SEED + 200,
        tracker=tracker,
        call_id=f"probe_local_{spec_key}_quiz_irony",
        expected_choice=p_irony["correct_letter"],
        loaded_local_model_id=loaded_id,
    )
    results.append(info)
    print(f"[{'PASS' if ok else 'FAIL'}] local:{loaded_id} | quiz -> choice={info.get('parsed_choice')} (exp={info.get('expected_choice')})")
    if not ok:
        all_ok = False

    return all_ok, results


async def async_main(args: argparse.Namespace) -> int:
    is_local = args.rail == "local"
    tracker = CostTracker(
        study_id=STUDY_ID,
        process_tag="probe_local" if is_local else "probe_cloud",
        results_dir=RESULTS_DIR,
        max_budget_usd=None if is_local else args.max_budget_usd,
        is_local=is_local,
        flush_every=1,
    )
    timeout = httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=30.0)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            if is_local:
                ok, details = await probe_local(client, args.model, tracker)
            else:
                mkeys = [m.strip() for m in args.models.split(",") if m.strip()]
                ok, details = await probe_cloud(client, tracker, args.deepseek_provider, mkeys)
    except BudgetExceededError as exc:
        print(f"BUDGET EXCEEDED: {exc}", file=sys.stderr)
        tracker.finalize()
        return 2

    summary = tracker.finalize()
    report = {
        "rail": args.rail,
        "deepseek_provider": args.deepseek_provider,
        "all_passed": ok,
        "cost_summary": summary,
        "calls": details,
    }
    out_path = RESULTS_DIR / f"probe_report_{args.rail}.json"
    atomic_write_json(out_path, report)
    print(
        f"\nProbe complete ({'ALL PASSED' if ok else 'FAILED'}) | "
        f"calls={summary['calls']} | cost=${summary['effective_cost_usd']:.6f} | saved={out_path}"
    )
    return 0 if ok else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Preflight probe for this study.")
    parser.add_argument("--rail", choices=["cloud", "local"], default="cloud")
    parser.add_argument("--models", default="deepseek,gpt6luna", help="Comma-separated cloud model keys to probe.")
    parser.add_argument("--deepseek-provider", choices=["sail", "deepinfra"], default="sail")
    parser.add_argument("--model", choices=["qwen3-4b", "llama-8b"], default=None)
    parser.add_argument("--max-budget-usd", type=float, default=0.05)
    args = parser.parse_args()
    raise SystemExit(asyncio.run(async_main(args)))


if __name__ == "__main__":
    main()
