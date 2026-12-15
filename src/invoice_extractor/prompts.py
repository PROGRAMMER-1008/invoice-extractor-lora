from __future__ import annotations

SYSTEM_PROMPT = """You extract fields from synthetic Indian GST invoice text.
Return exactly one JSON object matching schema version 1.0. Do not add markdown,
comments, explanations, or keys. Copy values from the invoice; never calculate,
guess, or repair a value. Use null when a requested scalar is absent or unreadable.
Dates must use YYYY-MM-DD. Money and quantities must be strings. The GSTIN-like
values in this project are fabricated identifiers beginning with SYNTH-GST.
"""


def messages_for_invoice(invoice_text: str, examples: list[dict] | None = None,
                         retry_after: str | None = None) -> list[dict]:
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example in examples or []:
        messages.extend([
            {"role": "user", "content": example["input_text"]},
            {"role": "assistant", "content": example["target_json"]},
        ])
    messages.append({"role": "user", "content": invoice_text})
    if retry_after is not None:
        messages.extend([
            {"role": "assistant", "content": retry_after},
            {"role": "user", "content": "The previous answer did not satisfy the JSON schema. "
             "Return the corrected extraction as exactly one JSON object. Do not add prose."},
        ])
    return messages

