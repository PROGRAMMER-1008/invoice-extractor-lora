from __future__ import annotations

import json
import random
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

from pydantic import ValidationError

from .schema import CENT, Invoice, money

SCALAR_PATHS = (
    "invoice_number", "invoice_date", "due_date", "currency", "vendor.name",
    "vendor.gstin", "buyer.name", "buyer.gstin", "subtotal", "taxes", "total",
)


def parse_output(raw: str) -> tuple[dict | None, str | None]:
    """Parse raw model text without repairing markdown fences or malformed JSON."""
    try:
        value = json.loads(raw.strip())
    except (json.JSONDecodeError, TypeError) as exc:
        return None, f"invalid_json: {exc.msg if isinstance(exc, json.JSONDecodeError) else exc}"
    if not isinstance(value, dict):
        return None, "top_level_json_must_be_an_object"
    try:
        validated = Invoice.model_validate(value)
    except ValidationError as exc:
        return value, f"schema_invalid: {exc.errors(include_url=False)}"
    return validated.as_json_dict(), None


def raw_json_valid(raw: str) -> bool:
    try:
        json.loads(raw.strip())
        return True
    except (json.JSONDecodeError, TypeError):
        return False


def _normal(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _normal(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        normalized = [_normal(item) for item in value]
        if normalized and all(isinstance(item, dict) and "description" in item for item in normalized):
            return sorted(normalized, key=lambda item: json.dumps(item, sort_keys=True))
        if normalized and all(isinstance(item, dict) and "type" in item for item in normalized):
            return sorted(normalized, key=lambda item: json.dumps(item, sort_keys=True))
        return normalized
    if isinstance(value, str):
        return " ".join(value.split()).casefold()
    return value


def _get_path(value: dict, path: str) -> Any:
    current: Any = value
    for part in path.split("."):
        current = current.get(part) if isinstance(current, dict) else None
    return current


def _item_counter(items: list[dict]) -> Counter:
    return Counter(json.dumps(_normal(item), sort_keys=True, separators=(",", ":")) for item in items)


def item_f1(expected: list[dict], predicted: list[dict]) -> dict[str, float]:
    truth = _item_counter(expected)
    guess = _item_counter(predicted)
    matches = sum((truth & guess).values())
    precision = matches / sum(guess.values()) if guess else float(not truth)
    recall = matches / sum(truth.values()) if truth else float(not guess)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def arithmetic_audit(value: dict) -> dict:
    """Check self-consistency using only values in the extracted JSON object."""
    try:
        invoice = Invoice.model_validate(value)
    except ValidationError as exc:
        return {"consistent": False, "errors": ["schema_invalid", *[e["msg"] for e in exc.errors()]]}
    errors: list[str] = []
    bases_by_rate: dict[Decimal, Decimal] = {}
    subtotal = Decimal("0.00")
    for index, item in enumerate(invoice.line_items):
        quantity = Decimal(item.quantity)
        unit_price = Decimal(item.unit_price)
        amount = Decimal(item.amount)
        expected_amount = (quantity * unit_price).quantize(CENT, rounding=ROUND_HALF_UP)
        if amount != expected_amount:
            errors.append(f"line_items[{index}].amount_mismatch")
        subtotal += amount
        rate = Decimal(item.tax_rate)
        bases_by_rate[rate] = bases_by_rate.get(rate, Decimal("0.00")) + amount
    subtotal = money(subtotal)
    if Decimal(invoice.subtotal) != subtotal:
        errors.append("subtotal_mismatch")

    components = {(tax.type, Decimal(tax.rate)): Decimal(tax.amount) for tax in invoice.taxes}
    if len(components) != len(invoice.taxes):
        errors.append("duplicate_tax_component")
    for full_rate, base in bases_by_rate.items():
        igst_key = ("IGST", full_rate)
        split_rate = full_rate / 2
        cgst_key, sgst_key = ("CGST", split_rate), ("SGST", split_rate)
        if igst_key in components and cgst_key not in components and sgst_key not in components:
            expected_keys = (igst_key,)
        elif cgst_key in components and sgst_key in components and igst_key not in components:
            expected_keys = (cgst_key, sgst_key)
        else:
            errors.append(f"tax_components_missing_or_ambiguous_for_rate_{full_rate}")
            continue
        for key in expected_keys:
            expected_amount = (base * key[1] / Decimal("100")).quantize(CENT, rounding=ROUND_HALF_UP)
            if components[key] != expected_amount:
                errors.append(f"tax_amount_mismatch_{key[0]}_{key[1]}")
    for kind, rate in components:
        full_rate = rate if kind == "IGST" else rate * 2
        if full_rate not in bases_by_rate:
            errors.append(f"unexpected_tax_component_{kind}_{rate}")

    tax_total = money(sum((Decimal(tax.amount) for tax in invoice.taxes), Decimal("0.00")))
    if Decimal(invoice.total) != money(subtotal + tax_total):
        errors.append("total_mismatch")
    return {"consistent": not errors, "errors": errors}


def score_one(expected: dict, raw: str) -> dict:
    parsed, parse_error = parse_output(raw)
    expected_obj = Invoice.model_validate(expected).as_json_dict()
    schema_valid = parsed is not None and parse_error is None
    predicted = parsed if schema_valid else {}
    field_matches = {
        path: schema_valid and _normal(_get_path(expected_obj, path)) == _normal(_get_path(predicted, path))
        for path in SCALAR_PATHS
    }
    items = item_f1(expected_obj["line_items"], predicted.get("line_items", []))
    audit = arithmetic_audit(predicted) if schema_valid else {"consistent": False, "errors": [parse_error or "schema_invalid"]}
    return {
        "json_valid": raw_json_valid(raw),
        "schema_valid": schema_valid,
        "parse_error": parse_error,
        "field_matches": field_matches,
        "item_f1": items,
        "invoice_exact_match": schema_valid and _normal(expected_obj) == _normal(predicted),
        "arithmetic_consistent": audit["consistent"],
        "arithmetic_errors": audit["errors"],
        "prediction": parsed,
        "raw_output": raw,
    }


def summarize(scored: list[dict]) -> dict:
    if not scored:
        return {"count": 0}
    field_accuracy = {
        key: sum(bool(row["field_matches"][key]) for row in scored) / len(scored)
        for key in SCALAR_PATHS
    }
    return {
        "count": len(scored),
        "valid_json_rate": sum(row["json_valid"] for row in scored) / len(scored),
        "schema_valid_rate": sum(row["schema_valid"] for row in scored) / len(scored),
        "field_accuracy": field_accuracy,
        "macro_field_accuracy": sum(field_accuracy.values()) / len(field_accuracy),
        "whole_invoice_exact_match": sum(row["invoice_exact_match"] for row in scored) / len(scored),
        "line_item_precision": sum(row["item_f1"]["precision"] for row in scored) / len(scored),
        "line_item_recall": sum(row["item_f1"]["recall"] for row in scored) / len(scored),
        "line_item_f1": sum(row["item_f1"]["f1"] for row in scored) / len(scored),
        "arithmetic_consistency_rate": sum(row["arithmetic_consistent"] for row in scored) / len(scored),
    }


def paired_bootstrap_delta(baseline: list[dict], tuned: list[dict], seed: int = 90210,
                           iterations: int = 3000) -> dict:
    if len(baseline) != len(tuned):
        raise ValueError("Paired benchmark arrays must have equal length")
    if not baseline:
        return {"delta": None, "ci95": [None, None]}
    differences = [int(t["invoice_exact_match"]) - int(b["invoice_exact_match"])
                   for b, t in zip(baseline, tuned, strict=True)]
    delta = sum(differences) / len(differences)
    rng = random.Random(seed)
    samples = sorted(
        sum(rng.choices(differences, k=len(differences))) / len(differences)
        for _ in range(iterations)
    )
    low = samples[int(0.025 * (iterations - 1))]
    high = samples[int(0.975 * (iterations - 1))]
    return {"delta": delta, "ci95": [low, high], "iterations": iterations,
            "seed": seed, "claim_improvement": low > 0.0}

