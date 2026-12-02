# Asymmetric Semantic Half-Lives in Six-Language AI Relays: Exact Specifications, Epistemic Caution, Irony Decay, and Script-Lock

> When an AI translates a message across six languages in a 12-hop chain, do core intent, technical units, caution hedges, and irony decay at the same speed?

Rivian Pratama (LAUREN'S CRIB) | Independent research note. LLMs were used for code scaffolding and editing.

![Figure](figure.png)

## Background

Multilingual AI translation pipelines are often evaluated by checking whether the gist of a message survives end to end. In engineering, compliance, and workplace communication, however, a single message carries multiple layers at once: the core action requested, exact numeric specifications and units, epistemic hedges signaling uncertainty, and subtle irony. If those layers decay at very different speeds, a translated message can pass gist checks while silently losing critical warnings or units.

## Methodology and Result

We evaluated 45 length-matched English passages across three classes (15 Technical Specs, 15 Hedged Caution memos, and 15 Subtle Irony notes) over 6,660 scored calls (`SEED = 202607`, zero LLM judges, 0 reasoning tokens) using four pinned cloud models: DeepSeek V4.1 Flash 1017, GPT 6 Luna, Qwen3.5-9B, and Llama-3.1-8B-Instruct. Each passage crossed a stateless 12-hop 6-Language Relay (Indonesian, Arabic, Japanese, Yoruba, Spanish, Mandarin Chinese in Latin-square order, returning to English on every even hop) alongside a paired 12-hop EN-to-EN Control.

On blind comprehension quizzes, DeepSeek V4.1 Flash (100.0% across all classes), GPT 6 Luna (93.3% to 100.0%), and Qwen3.5-9B (93.3% to 100.0%) protected core intent and passed TOST +/-5 pp equivalence against the EN-to-EN Control (all `p <= 0.0015`). Deterministic surface audits exposed a sharp hidden split inside those same passages: exact caution words decayed 4.0x to 9.2x faster than technical tokens in every model (all `p <= 0.0031`), with caution half-lives falling to 7.0 hops on DeepSeek (42.9% remaining), 8.1 hops on GPT 6 Luna (48.2%), 3.7 hops on Qwen3.5-9B (21.0%), and 2.1 hops on Llama-3.1-8B (13.3%), compared to 91.0% to 100.0% in EN-to-EN Control. Frontier models preserved core hold decisions by expanding length by +30.9% to +34.0% while erasing calibrated hedges like `tentative` (0/15) and `unverified` (0 to 1/15). Bare digits survived 35/35 (100%) in non-locked models, yet attached time units mutated silently (for example, 180 seconds becoming 180 milliseconds). Yoruba drove the largest single-round caution loss (-18.0 to -47.8 pp). Llama-3.1-8B also suffered cross-lingual script-lock, copying non-English hops verbatim on 138/270 even hops and leaving 33/45 (73.3%) Hop-12 outputs stuck outside English, causing all 10 of its Hop-12 polarity-inversion flags and all 4 of its Hop-12 irony collapses (73.3% accuracy).

## Conclusion

Multilingual AI relays do not degrade uniformly: core intent holds steady while calibrated caution hedges erode rapidly and attached units can mutate silently. Safe multilingual pipelines should keep numeric units, caution metadata, and target-script checks outside free-form prose. This study measures pure-AI translation chains only; an IRB-approved human follow-up should present blind Hop-0 and Hop-12 English memos to bilingual professionals to test whether eroded caution hedges lead human readers to approve premature actions.

## Repository Structure

- `note.pdf`: Full standalone research note with complete tables, protocol templates, and appendices.
- `figure.png`: Main summary figure rendered from the deterministic analysis script.
- `dataset.json`: Frozen deterministic benchmark dataset generated with a fixed random seed.
- `generate_dataset.py`: Deterministic benchmark generator and self-audit checks.
- `common.py`: Shared prompt templates, model configurations, and deterministic zero-judge scorers.
- `run_experiment.py`: Experiment execution harness with pinned model routing and resumable logging.
- `analyze.py`: Deterministic statistical inference, bootstrap confidence intervals, TOST equivalence checks, and figure plotting script.
- `probe.py`: Pre-execution endpoint verification script.
- `cost_tracker.py`: Standalone token and budget circuit-breaker logger.
- `requirements.txt`: Python dependencies.
- `results/cloud_*.jsonl`: Raw 12-hop relay, EN-to-EN control, and comprehension quiz logs across all four models.

## Reproducing the Analysis

All headline tables, deterministic scores, paired bootstrap confidence intervals, Holm-Bonferroni corrections, and TOST equivalence checks can be re-verified locally from the frozen logs at $0.00 API cost:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
python analyze.py
```

To inspect the full paper, tables, and protocol details, see [note.pdf](note.pdf).

To re-run live cloud or local model calls from scratch, copy `.env.example` to `.env`, set `OPENROUTER_API_KEY`, and inspect `python run_experiment.py --help`.

## License

Code in this repository is licensed under the MIT License. Datasets, raw execution logs, figures, and research text (`README.md` and `note.pdf`) are licensed under CC-BY-4.0. See [LICENSE](LICENSE) for full terms.
