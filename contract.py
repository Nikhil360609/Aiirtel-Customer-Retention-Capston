"""The extraction contract (Part E1), defined once.

The same dictionary writes the prompt (build_prompt) and checks the reply (check), so the two can
never drift apart. Nothing here repairs a reply: a malformed reply is reported, never fixed.
"""
import json

CONTRACT = {
    "reasoning": {"type": "string", "nullable": False, "rule": "one sentence"},
    "customer_name": {"type": "string", "nullable": True},
    "product": {"type": "string", "nullable": True},
    "issue_type": {"type": "string", "nullable": False,
                   "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "nullable": False, "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean", "nullable": False},
    "amount_inr": {"type": "number", "nullable": True},
}


def clean_for_prompt(text):
    """Remove exclamation marks and collapse every run of whitespace to one space."""
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Instruction, the contract, optional feedback, and last the line MESSAGE: <text>."""
    lines = ["Write only valid JSON following this contract:", json.dumps(CONTRACT)]
    if feedback:
        lines.append(feedback)
    lines.append("MESSAGE: " + text)
    return "\n".join(lines)


def _reject_constant(name):
    raise ValueError("%s is not valid JSON" % name)


def parse(raw):
    """Strict json.loads: anything that is not a JSON object raises ValueError.

    A reply wrapped in a markdown code fence is a parse failure; it is not unwrapped."""
    value = json.loads(raw, parse_constant=_reject_constant)  # JSONDecodeError is a ValueError
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object, got %s" % type(value).__name__)
    return value


def _type_ok(value, kind):
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)  # a boolean is not a number
    return False


def check(result):
    """Return the list of problems: missing keys, wrong types, values outside the allowed lists."""
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key %s" % key)
            continue
        value = result[key]
        if value is None:
            if not rule.get("nullable"):
                problems.append("%s must not be null" % key)
            continue
        if not _type_ok(value, rule["type"]):
            problems.append("%s must be a %s (got %r)" % (key, rule["type"], value))
        elif "allowed" in rule and value not in rule["allowed"]:
            problems.append("%s must be one of %s (got %r)" % (key, ", ".join(rule["allowed"]), value))
    return problems
