"""Part E1: validated ticket extraction with retry and feedback.

Run from the repository root:  python part_e_extract.py
"""
import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical", "sim": "technical",
                     "cancellation": "cancellation", "other": "other"}


def feedback_line(reason, detail):
    return "Your previous response was invalid: %s. Reply again with only a JSON object that follows the contract." % detail


def extract(ticket_id, text, max_attempts):
    """Ask the model up to max_attempts times. A failed attempt feeds its reason into the next prompt.

    Returns a dict with status (accepted or rejected), attempts, failure_reason (parse or validation,
    empty when accepted on the first try), the parsed result, and prompt_chars (every prompt sent)."""
    feedback, reason, prompt_chars = "", "", 0
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)  # feedback sits before MESSAGE:, which stays the last line
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as exc:
            reason, feedback = "parse", feedback_line("parse", "it is not a JSON object (%s)" % exc)
            continue
        problems = check(result)
        if problems:
            reason, feedback = "validation", feedback_line("validation", "; ".join(problems))
            continue
        return {"status": "accepted", "attempts": attempt, "failure_reason": "", "result": result,
                "prompt_chars": prompt_chars}
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": reason, "result": None,
            "prompt_chars": prompt_chars}


def run(sample, max_attempts):
    return [dict(ticket_id=row["ticket_id"], category=row["category"],
                 **extract(row["ticket_id"], row["prompt_text"], max_attempts)) for _, row in sample.iterrows()]


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)
    sample = tickets.sort_values("ticket_id").head(300).copy()
    sample["prompt_text"] = sample["text"].apply(clean_for_prompt)

    before, after = int(sample["text"].str.len().sum()), int(sample["prompt_text"].str.len().sum())
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump({"chars_before": before, "chars_after": after,
                   "reduction_pct": round(100.0 * (before - after) / before, 2)}, f, indent=2)

    trade, chosen = [], None
    for max_attempts in (1, 2, 3):
        results = run(sample, max_attempts)
        accepted = sum(r["status"] == "accepted" for r in results)
        trade.append({"max_attempts": max_attempts, "accepted": accepted, "rejected": len(results) - accepted,
                      "mean_attempts": round(sum(r["attempts"] for r in results) / len(results), 4),
                      "prompt_chars": sum(r["prompt_chars"] for r in results)})
        if max_attempts == 2:
            chosen = results
    pd.DataFrame(trade).to_csv("outputs/extraction_tradeoff.csv", index=False)

    rows = [{"ticket_id": r["ticket_id"], "status": r["status"], "attempts": r["attempts"],
             "failure_reason": r["failure_reason"],
             "issue_type": r["result"]["issue_type"] if r["result"] else "",
             "urgency": r["result"]["urgency"] if r["result"] else ""} for r in chosen]
    pd.DataFrame(rows).to_csv("outputs/extraction_results.csv", index=False)

    accepted = [r for r in chosen if r["status"] == "accepted"]
    agree = sum(r["result"]["issue_type"] == CATEGORY_TO_ISSUE[r["category"]] for r in accepted)
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump({"accepted": len(accepted), "issue_type_agreement": round(agree / len(accepted), 4)}, f, indent=2)

    print(pd.DataFrame(trade).to_string(index=False))
    print("\nPrompt cleaning:", open("outputs/prompt_cleaning.json").read().replace("\n", " "))
    print("Quality:", open("outputs/extraction_quality.json").read().replace("\n", " "))
    res = pd.DataFrame(rows)
    print("\nmax_attempts=2 ->", res["status"].value_counts().to_dict(), "| attempts of accepted:",
          res[res.status == "accepted"]["attempts"].value_counts().to_dict(),
          "| failure reasons:", res[res.status == "rejected"]["failure_reason"].value_counts().to_dict())


if __name__ == "__main__":
    main()
