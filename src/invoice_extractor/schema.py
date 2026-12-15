from __future__ import annotations

from datetime import date
from decimal import Decimal, ROUND_HALF_UP
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

Money = Annotated[str, StringConstraints(pattern=r"^-?\d+\.\d{2}$")]
Quantity = Annotated[str, StringConstraints(pattern=r"^\d+(?:\.\d{1,3})?$")]
Rate = Annotated[str, StringConstraints(pattern=r"^\d{1,2}\.\d{2}$")]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Party(StrictModel):
    name: str | None
    gstin: str | None

    @field_validator("gstin")
    @classmethod
    def only_synthetic_gstin(cls, value: str | None) -> str | None:
        if value is not None and re.fullmatch(r"SYNTH-GST-[0-9A-Z]{7}", value) is None:
            raise ValueError("v1 GSTIN values must use SYNTH-GST followed by seven uppercase alphanumerics")
        return value


class LineItem(StrictModel):
    description: str = Field(min_length=1)
    quantity: Quantity
    unit_price: Money
    amount: Money
    tax_rate: Rate


class TaxComponent(StrictModel):
    type: Literal["CGST", "SGST", "IGST"]
    rate: Rate
    amount: Money


class Invoice(StrictModel):
    schema_version: Literal["1.0"]
    invoice_number: str | None
    invoice_date: date | None
    due_date: date | None
    currency: Literal["INR"]
    vendor: Party
    buyer: Party
    line_items: list[LineItem]
    subtotal: Money
    taxes: list[TaxComponent]
    total: Money

    def as_json_dict(self) -> dict:
        return self.model_dump(mode="json")


CENT = Decimal("0.01")


def money(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def decimal_text(value: Decimal) -> str:
    return format(money(value), ".2f")


def quantity_text(value: Decimal) -> str:
    rendered = format(value.normalize(), "f")
    return rendered if "." in rendered else f"{rendered}.0"

