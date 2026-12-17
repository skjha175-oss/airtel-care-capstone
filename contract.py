"""Part E1: the extraction contract, defined once and used twice.

CONTRACT is the single definition. build_prompt() serialises it into the prompt, and check() reads the same dictionary to
validate the reply, so the allowed values exist in exactly one place. Nothing here repairs a malformed reply:
parse() is a strict json.loads and a reply wrapped in a code fence is a parse failure.
"""
import json

CONTRACT = {
    "reasoning": {"type": "string", "note": "one sentence"},
    "customer_name": {"type": "string", "nullable": True},
    "product": {"type": "string", "nullable": True},
    "issue_type": {"type": "string", "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": "number", "nullable": True},
}


def clean_for_prompt(text):
    """Remove shouting punctuation and collapse every run of whitespace to one space."""
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Instruction, the contract (serialised from CONTRACT), optional feedback, and last the line MESSAGE: <text>."""
    parts = ["Write only valid JSON following this contract.", json.dumps(CONTRACT)]
    if feedback:
        parts.append(feedback)
    parts.append("MESSAGE: " + text)
    return "\n".join(parts)


def parse(raw):
    """Strict parse: raises ValueError (json.JSONDecodeError is one) unless raw is exactly one JSON object."""
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("reply is valid JSON but not an object")
    return value


def _type_ok(value, kind):
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)   # a boolean is not a number
    return False


def check(result):
    """Return the list of problems: missing keys, wrong types, values outside the allowed lists. Empty list = valid."""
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
            problems.append("%s must be a %s" % (key, rule["type"]))
        elif "allowed" in rule and value not in rule["allowed"]:
            problems.append("%s must be one of %s" % (key, rule["allowed"]))
    return problems
