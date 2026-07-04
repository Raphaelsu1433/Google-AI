"""
pipeline.py
===========
Best-of-N  +  Verdict Loop pipeline.

For each problem:
  1. Generate N candidates in parallel (varied temperatures).
  2. Evaluate all candidates; if any solved → done.
  3. If none solved, take the best candidate and enter a verdict loop:
       - feed the failing test case back into the prompt
       - ask the model to fix its solution (up to MAX_RETRIES times)
       - re-evaluate after each retry; stop early on first AC

Usage
-----
  python pipeline.py                          # defaults
  python pipeline.py --n 3 --max-tests 3     # quick smoke run
  python pipeline.py --n 5 --retries 5 --out pipeline_results.json

Prerequisites
-------------
  - hard_subset.jsonl (run select_hard.py first)
  - MODEL_API_BASE / MODEL_NAME / MODEL_API_KEY env vars set
  - pip install openai
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from run_eval import extract_code, evaluate_problem, _meta

# ---------------------------------------------------------------------------
# Model call
# ---------------------------------------------------------------------------

def _call_model(prompt: str, temp: float) -> str:
    try:
        from openai import OpenAI
    except ImportError:
        sys.exit("pip install openai")

    import time

    base  = os.environ.get("MODEL_API_BASE", "http://localhost:8000/v1")
    model = os.environ.get("MODEL_NAME", "gemma-4")
    key   = os.environ.get("MODEL_API_KEY", "not-needed")

    client = OpenAI(base_url=base, api_key=key)
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temp,
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            if attempt < 2:
                print(f"    [warn] API error, retrying in 2s... ({e})")
                time.sleep(2)
            else:
                raise


# ---------------------------------------------------------------------------
# Step 1 — Generate N candidates (parallel)
# ---------------------------------------------------------------------------

_DEFAULT_TEMPS = [0.2, 0.6, 0.8, 1.0, 1.0, 1.0, 1.0, 1.0]

def generate_candidates(prompt: str, n: int = 5) -> list:
    temps = [_DEFAULT_TEMPS[i % len(_DEFAULT_TEMPS)] for i in range(n)]
    candidates = []
    with ThreadPoolExecutor(max_workers=n) as pool:
        future_to_idx = {
            pool.submit(_call_model, prompt, temps[i]): i
            for i in range(n)
        }
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                reply = future.result()
                code  = extract_code(reply)
                candidates.append({"idx": idx, "temp": temps[idx], "code": code})
                print(f"    candidate {idx + 1} ready  (temp={temps[idx]})")
            except Exception as exc:
                print(f"    [warn] candidate {idx + 1} failed: {exc}")
    candidates.sort(key=lambda c: c["idx"])
    return candidates


# ---------------------------------------------------------------------------
# Step 2 — Evaluate all candidates
# ---------------------------------------------------------------------------

def evaluate_candidates(problem: dict, candidates: list,
                         timeout: float, max_tests: int) -> list:
    for c in candidates:
        ev = evaluate_problem(problem, c["code"], timeout, max_tests)
        c["ev"] = ev
        status = "PASS" if ev["solved"] else f"{ev['tests_passed']}/{ev['num_tests']}"
        print(f"    candidate {c['idx'] + 1}: {status}")
    return candidates


# ---------------------------------------------------------------------------
# Step 3 — Pick the best candidate
# ---------------------------------------------------------------------------

def select_best(candidates: list) -> dict:
    def rank_key(c):
        ev = c["ev"]
        return (
            -int(ev["solved"]),
            -ev["tests_passed"],
            len(c["code"]),
        )
    return sorted(candidates, key=rank_key)[0]


# ---------------------------------------------------------------------------
# Step 4 — Verdict loop (retry with failing test feedback)
# ---------------------------------------------------------------------------

def _build_retry_prompt(original_prompt: str, ff: dict) -> str:
    return (
        f"{original_prompt}\n\n"
        f"---\n"
        f"Your previous solution was INCORRECT. Here is the failing test case:\n\n"
        f"  Input:\n    {ff['input']}\n\n"
        f"  Expected output:\n    {ff['expected']}\n\n"
        f"  Your output:\n    {ff['got']}\n\n"
        f"Please fix your solution and return the complete corrected program "
        f"enclosed in a ```python block."
    )


def verdict_loop(problem: dict, best: dict, original_prompt: str,
                 max_retries: int, timeout: float, max_tests: int) -> dict:
    """
    Starting from the best candidate that still failed, retry up to
    max_retries times by feeding the failing test back into the prompt.
    Returns the (possibly improved) candidate dict.
    """
    current = best

    for attempt in range(1, max_retries + 1):
        ff = current["ev"].get("first_failure")
        if not ff:
            break  # somehow already solved, stop

        print(f"    retry {attempt}/{max_retries}  "
              f"(test#{ff['index']} {ff['type']} — feeding back to model)")

        retry_prompt = _build_retry_prompt(original_prompt, ff)
        try:
            reply = _call_model(retry_prompt, temp=0.2)
            code  = extract_code(reply)
        except Exception as exc:
            print(f"    [warn] retry {attempt} model call failed: {exc}")
            continue

        ev = evaluate_problem(problem, code, timeout, max_tests)
        status = "PASS" if ev["solved"] else f"{ev['tests_passed']}/{ev['num_tests']}"
        print(f"    retry {attempt} result: {status}")

        # Always keep the better result
        if ev["tests_passed"] >= current["ev"]["tests_passed"]:
            current = {
                "idx":  f"retry{attempt}",
                "temp": 0.2,
                "code": code,
                "ev":   ev,
            }

        if ev["solved"]:
            break

    return current


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def load_subset(path: str) -> list:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def run_pipeline(problems: list, n: int, retries: int,
                 timeout: float, max_tests: int) -> tuple:
    results = []
    solved  = 0

    for prob_no, p in enumerate(problems, 1):
        title = p.get("title", "(untitled)")
        diff  = p.get("difficulty", "?")
        print(f"\n[{prob_no}/{len(problems)}] {diff:6s}  {title}")

        # --- Step 1: Generate ---
        print(f"  generating {n} candidates …")
        candidates = generate_candidates(p["prompt"], n=n)
        if not candidates:
            print("  ERROR: no candidates produced, skipping.")
            results.append({**_meta(p), "solved": False, "error": "no candidates"})
            continue

        # --- Step 2: Evaluate ---
        print("  evaluating …")
        candidates = evaluate_candidates(p, candidates, timeout, max_tests)

        # --- Step 3: Select best ---
        best = select_best(candidates)
        ev   = best["ev"]

        # --- Step 4: Verdict loop (only if not yet solved) ---
        used_retry = False
        if not ev["solved"] and retries > 0:
            print(f"  not solved — entering verdict loop (max {retries} retries) …")
            best = verdict_loop(p, best, p["prompt"], retries, timeout, max_tests)
            ev   = best["ev"]
            used_retry = True

        if ev["solved"]:
            solved += 1

        status = "PASS" if ev["solved"] else "FAIL"
        source = f"retry#{best['idx']}" if used_retry and ev["solved"] else f"candidate #{best['idx'] if isinstance(best['idx'], int) else best['idx']}"
        print(
            f"  ⇒ [{status}]  {source}  "
            f"{ev['tests_passed']}/{ev['num_tests']} tests"
        )

        if not ev["solved"] and ev.get("first_failure"):
            ff = ev["first_failure"]
            print(f"     test#{ff['index']} {ff['type']}")
            print(f"     input:    {ff['input']!r}")
            print(f"     expected: {ff['expected']!r}")
            print(f"     got:      {ff['got']!r}")

        results.append({
            **_meta(p),
            **ev,
            "solved_via":          "retry" if (used_retry and ev["solved"]) else "best_of_n",
            "best_candidate_idx":  best["idx"],
            "best_candidate_temp": best["temp"],
            "code":                best["code"],
            "n_candidates":        len(candidates),
            "all_scores": [
                {
                    "idx":          c["idx"],
                    "temp":         c["temp"],
                    "tests_passed": c["ev"]["tests_passed"],
                    "solved":       c["ev"]["solved"],
                }
                for c in candidates
            ],
        })

    return results, solved


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Best-of-N + Verdict Loop pipeline"
    )
    ap.add_argument("--subset",    default="hard_subset.jsonl")
    ap.add_argument("--out",       default="pipeline_results.json")
    ap.add_argument("--n",         type=int,   default=5,
                    help="Number of candidates to generate per problem")
    ap.add_argument("--retries",   type=int,   default=3,
                    help="Max verdict-loop retries after Best-of-N fails (0 = disabled)")
    ap.add_argument("--timeout",   type=float, default=10.0)
    ap.add_argument("--max-tests", type=int,   default=0,
                    help="Cap tests per problem (0 = all)")
    args = ap.parse_args()

    if not os.path.exists(args.subset):
        sys.exit(
            f"Subset file not found: {args.subset}\n"
            f"Run:  python select_hard.py --n 5"
        )

    problems = load_subset(args.subset)
    print(f"Loaded {len(problems)} problems  |  {args.n} candidates  |  {args.retries} retries\n")

    results, solved = run_pipeline(
        problems,
        n         = args.n,
        retries   = args.retries,
        timeout   = args.timeout,
        max_tests = args.max_tests,
    )

    total = len(problems)
    score = solved / total if total else 0.0
    print(f"\n==== SCORE: {solved}/{total} solved  ({score:.0%}) ====")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "summary": {
                    "total":        total,
                    "solved":       solved,
                    "score":        score,
                    "n_candidates": args.n,
                    "retries":      args.retries,
                    "model":        os.environ.get("MODEL_NAME", "(default)"),
                    "timeout":      args.timeout,
                    "max_tests":    args.max_tests,
                },
                "results": results,
            },
            fh, indent=2, ensure_ascii=False,
        )
    print(f"Wrote detail → {args.out}")


if __name__ == "__main__":
    main()