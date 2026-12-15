"""Schema validation for the subscriber records (Part A, task 4).

validate_record() reports problems; it never changes a value. A contract written
"One-Year" is therefore a violation, even though the cleaning code later fixes it.
"""

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_VALUES = {"", "NA", "null", "None"}


def is_missing(value):
    """True for None, an empty string (after trimming) and the placeholders NA, null, None."""
    if value is None:
        return True
    return str(value).strip() in MISSING_VALUES


def safe_float(value):
    """Convert to float, or return None when the value cannot be read as a finite number."""
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def safe_int(value):
    """Convert to int, or return None. "30" and "30.0" both give 30; "30.5" and "abc" give None."""
    text = str(value).strip()
    try:
        return int(text)
    except (TypeError, ValueError):
        pass
    number = safe_float(text)
    if number is not None and number.is_integer():
        return int(number)
    return None


def validate_record(record, schema):
    """Return a list of (field, rule) pairs that the record breaks.

    Rules are checked in this order for every field: required, type, min, max, allowed.
    A missing value breaks `required` and stops further checks on that field; a value that cannot
    be converted breaks `type` and also stops further checks on that field.
    """
    problems = []
    for field, rules in schema.items():
        value = record.get(field)

        if is_missing(value):
            if rules.get("required"):
                problems.append((field, "required"))
            continue

        kind = rules.get("type", "str")
        if kind == "int":
            converted = safe_int(value)
        elif kind == "float":
            converted = safe_float(value)
        else:
            converted = str(value)
        if converted is None:
            problems.append((field, "type"))
            continue

        if "min" in rules and converted < rules["min"]:
            problems.append((field, "min"))
        if "max" in rules and converted > rules["max"]:
            problems.append((field, "max"))
        if "allowed" in rules and converted not in rules["allowed"]:
            problems.append((field, "allowed"))
    return problems
