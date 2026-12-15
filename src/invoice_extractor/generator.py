from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Iterable

from .schema import CENT, decimal_text, money, quantity_text

SCHEMA_VERSION = "1.0"
LAYOUTS = tuple(f"layout_{number:02d}" for number in range(1, 17))
TRAIN_LAYOUTS = LAYOUTS[:12]
OOD_LAYOUTS = LAYOUTS[12:]
SPLIT_SIZES = {"train": 2000, "validation": 200, "test_iid": 300, "test_ood": 300}
SPLIT_SEEDS = {"train": 3407, "validation": 7319, "test_iid": 20261119, "test_ood": 86173}

VENDORS = (
    "Aster Components", "Blue River Supplies", "Cedar Office Works", "Dawn Industrial",
    "Evergreen Systems", "Fable Textiles", "Granite Tools", "Harbor Packaging",
    "Indigo Retail Group", "Juniper Labs", "Kite Electricals", "Lumen Foods",
    "Maple Stationery", "Northstar Hardware", "Olive Medical Stores", "Pioneer Traders",
    "Quartz Manufacturing", "Redwood Logistics", "Silverline Services", "Tamarind Foods",
    "Umber Distributors", "Violet Telecom", "Willow Chemicals", "Zenith Equipment",
)
BUYERS = (
    "Cobalt Research", "Delta Learning Centre", "Elm Street Clinic", "Fern Hospitality",
    "Golden Gate Studios", "Hilltop Engineering", "Ivory Book House", "Jade Kitchens",
    "Keystone Services", "Lotus Mobility", "Marigold Developers", "Noble Care Centre",
    "Orchid Design House", "Peacock Foods", "Riverbend Academy", "Summit Fitness",
    "Topaz Builders", "Unity Consulting", "Valley View Hotels", "Westwind Farms",
    "Xylem Analytics", "Yellow Brick Retail", "Zen Garden Cafe", "Amber Events",
)
PRODUCTS = (
    "A4 copier paper", "LED panel light", "network switch", "cotton safety gloves",
    "stainless steel fasteners", "packaging cartons", "office chair", "thermal receipt rolls",
    "laboratory glassware", "cleaning concentrate", "USB-C docking station", "ceramic tiles",
    "industrial lubricant", "folding tables", "wireless barcode scanner", "first-aid supplies",
    "printer toner cartridge", "reusable food container", "copper cable", "protective eyewear",
    "water filter cartridge", "microfiber cloth", "paper labels", "storage bins",
)
TAX_RATES = (Decimal("5.00"), Decimal("12.00"), Decimal("18.00"), Decimal("28.00"))
DATE_FORMATS = ("%d-%m-%Y", "%d/%m/%Y", "%d %b %Y", "%Y-%m-%d", "%d.%m.%Y")


@dataclass(frozen=True)
class Layout:
    layout_id: str
    family: str
    title: str
    order: tuple[str, ...]
    style: str
    labels: tuple[str, str, str, str]
    table_labels: tuple[str, str, str, str, str]


_BASE_LABELS = ("Invoice No", "Invoice Date", "Due Date", "Currency")
_BASE_TABLE = ("Description", "Qty", "Unit Price", "Amount", "GST Rate")


def _layout(number: int, title: str, order: tuple[str, ...], style: str,
            labels: tuple[str, str, str, str] = _BASE_LABELS,
            table: tuple[str, str, str, str, str] = _BASE_TABLE) -> Layout:
    return Layout(f"layout_{number:02d}", f"family_{number:02d}", title, order, style, labels, table)


LAYOUT_SPECS = (
    _layout(1, "TAX INVOICE", ("meta", "vendor", "buyer", "items", "totals"), "table"),
    _layout(2, "INVOICE / GST", ("vendor", "meta", "items", "buyer", "totals"), "pipe",
            ("Document Ref", "Dated", "Pay By", "Currency"),
            ("Item / Service", "Units", "Rate Each", "Line Value", "Tax %")),
    _layout(3, "COMMERCIAL INVOICE", ("meta", "buyer", "vendor", "totals", "items"), "bullets",
            ("Bill No.", "Issue date", "Payment due", "Currency code")),
    _layout(4, "GOODS AND SERVICES TAX INVOICE", ("vendor", "buyer", "meta", "items", "totals"), "table",
            ("Invoice #", "Invoice date", "Due date", "Currency")),
    _layout(5, "SALES BILL", ("buyer", "meta", "vendor", "items", "totals"), "compact",
            ("Ref:", "Date:", "Due:", "CCY:")),
    _layout(6, "INVOICE", ("vendor", "meta", "buyer", "totals", "items"), "table",
            ("Bill reference", "Date of supply", "Settlement date", "Currency")),
    _layout(7, "GST TAX INVOICE", ("meta", "vendor", "items", "buyer", "totals"), "bullets",
            ("Invoice identifier", "Issued on", "Due on", "Currency")),
    _layout(8, "TAX DOCUMENT", ("buyer", "vendor", "meta", "items", "totals"), "pipe",
            ("Invoice ID", "Date", "Due date", "Currency")),
    _layout(9, "SUPPLY INVOICE", ("meta", "items", "vendor", "buyer", "totals"), "compact",
            ("Doc No", "Dated on", "Payable by", "Currency")),
    _layout(10, "GST BILL", ("vendor", "buyer", "items", "meta", "totals"), "table",
            ("Invoice No.", "Invoice Dt.", "Due Dt.", "Currency")),
    _layout(11, "INVOICE DETAILS", ("items", "meta", "vendor", "buyer", "totals"), "pipe",
            ("Document no", "Transaction date", "Payment deadline", "Currency")),
    _layout(12, "TAX INVOICE COPY", ("buyer", "meta", "items", "totals", "vendor"), "bullets",
            ("Invoice Number", "Date of invoice", "Due Date", "Currency")),
    # Four deliberately held-out layout families.
    _layout(13, "PURCHASE RECORD :: TAX", ("totals", "items", "buyer", "meta", "vendor"), "pipe",
            ("Voucher ref", "Transaction timestamp", "Clear by", "Denomination"),
            ("Particulars", "Count", "Per unit INR", "Net INR", "Tax pct")),
    _layout(14, "INVOICE [GST REGISTER]", ("vendor", "items", "totals", "meta", "buyer"), "compact",
            ("Txn number", "Issue date", "Credit due", "Settlement currency")),
    _layout(15, "BILLING STATEMENT", ("buyer", "items", "meta", "totals", "vendor"), "bullets",
            ("Statement ID", "Created", "Please pay by", "Currency unit")),
    _layout(16, "GST / SUPPLY NOTE", ("items", "vendor", "buyer", "totals", "meta"), "pipe",
            ("Reference code", "Supply date", "Final payment date", "Monetary unit"),
            ("Goods or service", "Units sold", "Unit cost", "Value", "GST percentage")),
)
LAYOUT_BY_ID = {layout.layout_id: layout for layout in LAYOUT_SPECS}


def _fmt_date(value: date | str | None, rng: random.Random) -> str:
    if value is None:
        return "Not specified"
    if isinstance(value, str):
        value = date.fromisoformat(value)
    return value.strftime(rng.choice(DATE_FORMATS))


def _party_lines(label: str, party: dict, style: str) -> str:
    if style == "compact":
        return f"{label}: {party['name']} | GSTIN {party['gstin']}"
    return f"{label}\nName: {party['name']}\nGSTIN: {party['gstin']}"


def _render_items(lines: list[dict], layout: Layout) -> str:
    labels = layout.table_labels
    if layout.style == "bullets":
        out = ["ITEMS"]
        for i, item in enumerate(lines, start=1):
            out.append(
                f"{i}) {item['description']} — Qty {item['quantity']} × INR {item['unit_price']} "
                f"= INR {item['amount']} (GST {item['tax_rate']}%)"
            )
        return "\n".join(out)
    if layout.style == "pipe":
        out = ["ITEMS", " | ".join(labels)]
        out.extend(
            " | ".join((item["description"], item["quantity"], item["unit_price"],
                         item["amount"], item["tax_rate"]))
            for item in lines
        )
        return "\n".join(out)
    if layout.style == "compact":
        return "ITEMS\n" + "\n".join(
            f"{item['description']}  {item['quantity']} @ {item['unit_price']} = {item['amount']} GST {item['tax_rate']}%"
            for item in lines
        )
    out = ["ITEMS", "\t".join(labels)]
    out.extend(
        "\t".join((item["description"], item["quantity"], item["unit_price"],
                    item["amount"], item["tax_rate"]))
        for item in lines
    )
    return "\n".join(out)


def render_invoice(record: dict, layout_id: str, rng: random.Random) -> str:
    layout = LAYOUT_BY_ID[layout_id]
    labels = layout.labels
    due_line = f"{labels[2]}: {_fmt_date(record['due_date'], rng)}"
    if record["due_date"] is None and rng.random() < 0.65:
        due_line = ""
    meta_lines = [
        f"{labels[0]}: {record['invoice_number']}",
        f"{labels[1]}: {_fmt_date(record['invoice_date'], rng)}",
        due_line,
        f"{labels[3]}: INR",
    ]
    sections = {
        "meta": "\n".join(x for x in meta_lines if x),
        "vendor": _party_lines("SUPPLIER", record["vendor"], layout.style),
        "buyer": _party_lines("BILL TO", record["buyer"], layout.style),
        "items": _render_items(record["line_items"], layout),
        "totals": "\n".join([
            f"SUBTOTAL INR {record['subtotal']}",
            *[f"{tax['type']} {tax['rate']}% INR {tax['amount']}" for tax in record["taxes"]],
            f"TOTAL PAYABLE INR {record['total']}",
        ]),
    }
    text = f"{layout.title}\n" + "\n\n".join(sections[key] for key in layout.order)
    # Formatting-only noise keeps the labels intact and the task within text extraction.
    if rng.random() < 0.35:
        text = text.replace(": ", " :  ")
    if rng.random() < 0.20:
        text = text.replace("\n\n", "\n")
    if rng.random() < 0.15:
        text = text.replace("TOTAL PAYABLE", "AMOUNT DUE")
    return text


def _fake_party(name: str, serial: int) -> dict:
    # Marker makes it impossible to mistake these values for real GSTINs.
    return {"name": name, "gstin": f"SYNTH-GST-{serial:07d}"}


def make_record(rng: random.Random, split: str, index: int, entity_offset: int) -> dict:
    year_day = date(2023, 1, 1) + timedelta(days=rng.randrange(0, 1461))
    due_date = year_day + timedelta(days=rng.choice((7, 15, 30, 45))) if rng.random() > 0.28 else None
    serial = entity_offset + index
    vendor = _fake_party(f"{rng.choice(VENDORS)} {serial:04d}", serial * 2 + 1)
    buyer = _fake_party(f"{rng.choice(BUYERS)} {serial:04d}", serial * 2 + 2)
    lines = []
    for item_index in range(rng.randint(1, 5)):
        quantity = Decimal(str(rng.choice((1, 2, 3, 4, 5, 10, 12, 0.5, 1.5, 2.5))))
        unit_price = Decimal(rng.randrange(125, 24000)) + Decimal(rng.choice((0, 0.25, 0.50, 0.75)))
        amount = (quantity * unit_price).quantize(CENT, rounding=ROUND_HALF_UP)
        lines.append({
            "description": rng.choice(PRODUCTS),
            "quantity": quantity_text(quantity),
            "unit_price": decimal_text(unit_price),
            "amount": decimal_text(amount),
            "tax_rate": f"{rng.choice(TAX_RATES):.2f}",
        })
    subtotal = sum((Decimal(item["amount"]) for item in lines), Decimal("0.00"))
    interstate = rng.random() < 0.35
    component_bases: dict[tuple[str, Decimal], Decimal] = {}
    for item in lines:
        rate = Decimal(item["tax_rate"])
        if interstate:
            key = ("IGST", rate)
            component_bases[key] = component_bases.get(key, Decimal("0.00")) + Decimal(item["amount"])
        else:
            half_rate = rate / 2
            for kind in ("CGST", "SGST"):
                key = (kind, half_rate)
                component_bases[key] = component_bases.get(key, Decimal("0.00")) + Decimal(item["amount"])
    taxes = []
    for (kind, rate), base in sorted(component_bases.items(), key=lambda pair: (pair[0][0], pair[0][1])):
        amount = (base * rate / Decimal("100")).quantize(CENT, rounding=ROUND_HALF_UP)
        taxes.append({"type": kind, "rate": f"{rate:.2f}", "amount": decimal_text(amount)})
    total = subtotal + sum((Decimal(tax["amount"]) for tax in taxes), Decimal("0.00"))
    return {
        "example_id": f"{split.upper()}-{index:06d}",
        "invoice_number": f"INV-{split[:2].upper()}-{rng.randrange(100000, 999999)}",
        "invoice_date": year_day.isoformat(),
        "due_date": due_date.isoformat() if due_date else None,
        "currency": "INR",
        "vendor": vendor,
        "buyer": buyer,
        "line_items": lines,
        "subtotal": decimal_text(subtotal),
        "taxes": taxes,
        "total": decimal_text(total),
    }


def to_target(record: dict) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "invoice_number": record["invoice_number"],
        "invoice_date": record["invoice_date"],
        "due_date": record["due_date"],
        "currency": record["currency"],
        "vendor": record["vendor"],
        "buyer": record["buyer"],
        "line_items": record["line_items"],
        "subtotal": record["subtotal"],
        "taxes": record["taxes"],
        "total": record["total"],
    }


def build_examples(split: str, count: int, seed: int) -> list[dict]:
    if split not in SPLIT_SIZES:
        raise ValueError(f"Unknown split: {split}")
    rng = random.Random(seed)
    layouts = TRAIN_LAYOUTS if split != "test_ood" else OOD_LAYOUTS
    entity_offset = {"train": 100000, "validation": 200000, "test_iid": 300000, "test_ood": 400000}[split]
    examples = []
    for index in range(count):
        record = make_record(rng, split, index, entity_offset)
        layout_id = layouts[index % len(layouts)]
        text_rng = random.Random(seed * 31 + index * 17)
        text = render_invoice(record, layout_id, text_rng)
        target = to_target(record)
        examples.append({
            "example_id": record["example_id"],
            "layout_id": layout_id,
            "layout_family": LAYOUT_BY_ID[layout_id].family,
            "input_text": text,
            "target": target,
            "target_json": json.dumps(target, ensure_ascii=False, indent=2),
        })
    return examples


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    return count


def generate_dataset(output_dir: Path, counts: dict[str, int] | None = None,
                     seeds: dict[str, int] | None = None) -> dict:
    counts = counts or SPLIT_SIZES
    seeds = seeds or SPLIT_SEEDS
    output_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict] = {}
    for split in ("train", "validation", "test_iid", "test_ood"):
        examples = build_examples(split, counts[split], seeds[split])
        path = output_dir / f"{split}.jsonl"
        row_count = write_jsonl(path, examples)
        files[split] = {
            "path": path.name,
            "count": row_count,
            "sha256": _sha256(path),
            "layout_ids": sorted({row["layout_id"] for row in examples}),
        }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generator_version": "0.1.0",
        "seed_by_split": seeds,
        "counts": counts,
        "train_layouts": TRAIN_LAYOUTS,
        "ood_layouts": OOD_LAYOUTS,
        "money_rounding": "ROUND_HALF_UP to 0.01 INR",
        "synthetic_identifiers": "GSTIN-like values use SYNTH-GST prefix and are not valid real identifiers",
        "files": files,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_sha256"] = _sha256(manifest_path)
    (output_dir / "manifest.sha256").write_text(
        f"{manifest['manifest_sha256']}  {manifest_path.name}\n", encoding="ascii"
    )
    return manifest

