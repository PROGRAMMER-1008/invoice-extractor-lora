from __future__ import annotations

import html
import json
import urllib.error
import urllib.request

import gradio as gr

DEFAULT_API = "http://127.0.0.1:8000"
MAX_INPUT_CHARS = 16_000
APP_THEME = gr.themes.Soft(
    primary_hue="teal",
    secondary_hue="emerald",
    neutral_hue="slate",
    radius_size="lg",
    spacing_size="md",
)

SAMPLES = {
    "Single item · standard GST": """TAX INVOICE

Invoice No: INV-SAMPLE-100204
Invoice Date: 14-10-2026
Due Date: 29-10-2026
Currency: INR

SUPPLIER
Name: Aster Components 2041
GSTIN: SYNTH-GST-0204083

BILL TO
Name: Cobalt Research 2041
GSTIN: SYNTH-GST-0204084

ITEMS
Description\tQty\tUnit Price\tAmount\tGST Rate
network switch\t2\t1250.00\t2500.00\t18.00

SUBTOTAL INR 2500.00
CGST 9.00% INR 225.00
SGST 9.00% INR 225.00
TOTAL PAYABLE INR 2950.00""",
    "Two items · mixed GST rates": """TAX INVOICE

Invoice No: INV-SAMPLE-204811
Invoice Date: 06-11-2026
Due Date: 21-11-2026
Currency: INR

SUPPLIER
Name: Juniper Labs 310044
GSTIN: SYNTH-GST-0401881

BILL TO
Name: Marigold Systems 310044
GSTIN: SYNTH-GST-0401882

ITEMS
Description\tQty\tUnit Price\tAmount\tGST Rate
copper cable roll\t2\t500.00\t1000.00\t18.00
LED strip kit\t4\t250.00\t1000.00\t12.00

SUBTOTAL INR 2000.00
CGST 9.00% INR 90.00
SGST 9.00% INR 90.00
CGST 6.00% INR 60.00
SGST 6.00% INR 60.00
TOTAL PAYABLE INR 2300.00""",
}

EMPTY_STATUS = """<div class="empty-state">
  <div class="empty-mark">↗</div>
  <div class="empty-title">Your extraction will appear here</div>
  <div class="empty-copy">Add invoice text, then run the local model.</div>
</div>"""

APP_CSS = """
.gradio-container {
  max-width: 1320px !important;
  margin: 0 auto !important;
  background: #f4f7f5 !important;
  color: #152521 !important;
}
body { background: #f4f7f5 !important; }
footer { display: none !important; }
#app-shell { padding: 22px 18px 14px; }
.hero {
  position: relative;
  overflow: hidden;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 28px;
  margin-bottom: 22px;
  padding: 30px 34px;
  border-radius: 24px;
  color: #f4fbf8;
  background: radial-gradient(circle at 83% 0%, rgba(59, 170, 145, .28), transparent 33%),
              linear-gradient(118deg, #102b28 0%, #163a35 57%, #23584f 100%);
  box-shadow: 0 16px 36px rgba(23, 59, 51, .13);
}
.hero:after {
  content: "";
  position: absolute;
  right: 16%;
  top: -120px;
  width: 280px;
  height: 280px;
  border: 1px solid rgba(225, 255, 245, .10);
  border-radius: 50%;
  box-shadow: 0 0 0 32px rgba(225, 255, 245, .025), 0 0 0 68px rgba(225, 255, 245, .02);
  pointer-events: none;
}
.hero-copy, .hero-meta { position: relative; z-index: 1; }
.brand-row { display: flex; align-items: center; gap: 12px; margin-bottom: 22px; }
.brand-mark {
  display: grid; place-items: center; width: 38px; height: 38px;
  border: 1px solid rgba(255,255,255,.24); border-radius: 12px;
  color: #9ce3cc; font-size: 13px; font-weight: 800; letter-spacing: -.04em;
  background: rgba(255,255,255,.08);
}
.brand-name { color: #f5fbf8; font-size: 13px; font-weight: 700; letter-spacing: .12em; }
.brand-sub { color: #a9c5bc; font-size: 11px; letter-spacing: .04em; }
.eyebrow { margin-bottom: 8px; color: #8cd6bf; font-size: 10px; font-weight: 800; letter-spacing: .18em; }
.hero h1 { margin: 0; color: #fff; font-size: clamp(28px, 4vw, 42px); line-height: 1.08; letter-spacing: -.045em; }
.hero p { max-width: 650px; margin: 12px 0 0; color: #c2d8d0; font-size: 14px; line-height: 1.65; }
.hero-meta { min-width: 190px; text-align: right; }
.local-pill {
  display: inline-flex; align-items: center; gap: 8px; padding: 9px 12px;
  border: 1px solid rgba(161, 228, 205, .28); border-radius: 999px;
  color: #c5f0df; background: rgba(19, 83, 67, .38);
  font-size: 10px; font-weight: 800; letter-spacing: .12em;
}
.local-dot { width: 7px; height: 7px; border-radius: 50%; background: #79dfb4; box-shadow: 0 0 0 4px rgba(121,223,180,.14); }
.model-meta { margin-top: 12px; color: #a9c5bc; font-size: 11px; }
.workspace { align-items: stretch !important; gap: 18px !important; }
.panel {
  height: 100%; padding: 23px !important; border: 1px solid #e1e9e5 !important;
  border-radius: 20px !important; background: #fff !important;
  box-shadow: 0 8px 24px rgba(25, 52, 44, .045) !important;
}
.panel-title { display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; margin-bottom: 18px; }
.panel-kicker { color: #568475; font-size: 10px; font-weight: 800; letter-spacing: .15em; }
.panel-heading { margin: 5px 0 0; color: #18332d; font-size: 19px; font-weight: 750; letter-spacing: -.025em; }
.panel-hint { margin-top: 6px; color: #768780; font-size: 12px; line-height: 1.5; }
.step-index { display: grid; place-items: center; min-width: 32px; height: 32px; border-radius: 10px; color: #327765; background: #e9f5f0; font-size: 11px; font-weight: 800; }
.subtle-label { margin: 3px 0 7px; color: #657770; font-size: 11px; font-weight: 700; }
#invoice-input textarea {
  min-height: 355px !important; border: 1px solid #dfe9e4 !important;
  border-radius: 13px !important; background: #fbfdfc !important;
  color: #253a34 !important; font-family: ui-monospace, Consolas, monospace !important;
  font-size: 12px !important; line-height: 1.65 !important;
}
#invoice-input textarea:focus { border-color: #69bba2 !important; box-shadow: 0 0 0 3px rgba(82,171,142,.13) !important; }
.sample-select input, .sample-select [role="combobox"] { border-radius: 11px !important; }
.action-row { gap: 10px !important; margin-top: 14px !important; }
#extract-button {
  min-height: 48px !important; border: none !important; border-radius: 12px !important;
  color: white !important; background: linear-gradient(100deg, #167a63, #269a78) !important;
  box-shadow: 0 7px 15px rgba(28, 132, 101, .18) !important;
  font-weight: 750 !important; letter-spacing: .01em !important;
}
#extract-button:hover { filter: brightness(1.04); transform: translateY(-1px); }
#clear-button { min-height: 44px !important; border-radius: 11px !important; }
.input-foot { display: flex; justify-content: space-between; gap: 10px; margin-top: 9px; color: #81918a; font-size: 10px; }
.right-panel { min-height: 560px; }
.result-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 9px; margin: 0 0 14px; }
.metric-card { min-height: 78px; padding: 12px 13px; border: 1px solid #e6eeea; border-radius: 13px; background: #fbfdfc; }
.metric-label { color: #7c8d85; font-size: 9px; font-weight: 800; letter-spacing: .1em; }
.metric-value { margin-top: 8px; color: #263d35; font-size: 14px; font-weight: 750; }
.metric-value.ok { color: #14805e; }
.metric-value.warn { color: #ae6937; }
.metric-note { margin-top: 4px; color: #8a9992; font-size: 10px; }
.notice { margin: 0 0 14px; padding: 11px 13px; border-radius: 11px; font-size: 12px; line-height: 1.5; }
.notice.warn { border: 1px solid #f2dfc6; color: #82552c; background: #fff9ef; }
.notice.error { border: 1px solid #f0d0cc; color: #8e4039; background: #fff5f3; }
.notice.success { border: 1px solid #d9eee4; color: #376f59; background: #f2fbf6; }
.empty-state { display: grid; place-items: center; min-height: 370px; padding: 22px; border: 1px dashed #d8e4de; border-radius: 15px; text-align: center; background: linear-gradient(145deg,#fbfdfc,#f7faf8); }
.empty-mark { display: grid; place-items: center; width: 48px; height: 48px; margin-bottom: 12px; border-radius: 15px; color: #39866f; background: #e7f5ef; font-size: 22px; }
.empty-title { color: #355247; font-size: 14px; font-weight: 700; }
.empty-copy { margin-top: 5px; color: #82928a; font-size: 12px; }
#result-json { border: 1px solid #e6eeea !important; border-radius: 14px !important; overflow: hidden; }
#result-json .table-wrap, #result-json pre { background: #fbfdfc !important; }
.footer { display: flex; justify-content: space-between; gap: 12px; padding: 15px 6px 0; color: #82928b; font-size: 10px; }
.footer strong { color: #4e7568; font-weight: 700; }
@media (max-width: 820px) {
  #app-shell { padding: 12px 7px; }
  .hero { align-items: flex-start; flex-direction: column; padding: 23px; }
  .hero-meta { text-align: left; }
  .panel { padding: 17px !important; }
  #invoice-input textarea { min-height: 285px !important; }
  .result-grid { grid-template-columns: 1fr; }
  .footer { flex-direction: column; }
}
"""


def _escape(value: object) -> str:
    return html.escape(str(value), quote=True)


def _status_panel(result: dict | None = None, error: str | None = None) -> str:
    if error:
        return f'<div class="notice error">{_escape(error)}</div>'
    if result is None:
        return EMPTY_STATUS

    schema_valid = bool(result.get("schema_valid"))
    arithmetic = result.get("arithmetic_consistent")
    latency = float(result.get("latency_ms") or 0) / 1000
    tokens = int(result.get("generation_tokens") or 0)
    token_limited = bool(result.get("generation_hit_token_limit"))
    warnings = result.get("warnings") or []

    arithmetic_label = "Consistent" if arithmetic is True else "Needs review" if arithmetic is False else "Not assessed"
    arithmetic_class = "ok" if arithmetic is True else "warn" if arithmetic is False else ""
    cards = (
        ("SCHEMA", "Valid" if schema_valid else "Invalid", "ok" if schema_valid else "warn", "Output contract"),
        ("ARITHMETIC", arithmetic_label, arithmetic_class, "Internal consistency"),
        ("LATENCY", f"{latency:.1f}s", "", f"{tokens:,} generated tokens"),
    )
    cards_html = "".join(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value {css_class}">{_escape(value)}</div>'
        f'<div class="metric-note">{_escape(note)}</div></div>'
        for label, value, css_class, note in cards
    )
    if warnings:
        warning_items = "".join(f"<li>{_escape(item)}</li>" for item in warnings)
        notice = f'<div class="notice warn"><ul>{warning_items}</ul></div>'
    elif token_limited:
        notice = '<div class="notice warn">The answer reached its token limit and may be incomplete.</div>'
    else:
        notice = '<div class="notice success">Extraction completed locally. Review the values before use.</div>'
    if result.get("retry_used"):
        notice += '<div class="notice warn">A single schema retry was used.</div>'
    return f'<div class="result-grid">{cards_html}</div>{notice}'


def submit(invoice_text: str) -> tuple[dict | None, str]:
    if not invoice_text or not invoice_text.strip():
        return None, _status_panel(error="Add invoice text or load one of the synthetic examples.")
    if len(invoice_text) > MAX_INPUT_CHARS:
        return None, _status_panel(error=f"Invoice text is longer than {MAX_INPUT_CHARS:,} characters.")

    payload = json.dumps({"invoice_text": invoice_text}).encode("utf-8")
    request = urllib.request.Request(
        DEFAULT_API + "/extract",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        return None, _status_panel(error=f"The local API returned HTTP {exc.code}: {detail}")
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return None, _status_panel(error=f"Could not reach the local extraction service: {exc}")
    return result.get("extraction"), _status_panel(result)


def _load_sample(name: str) -> tuple[str, str]:
    sample = SAMPLES.get(name, SAMPLES["Single item · standard GST"])
    return sample, _character_count(sample)


def _character_count(text: str | None) -> str:
    count = len(text or "")
    return f"{count:,} / {MAX_INPUT_CHARS:,} characters"


def build_app():
    with gr.Blocks(
        title="Invoice Extractor · Local AI Workspace",
        fill_width=True,
        analytics_enabled=False,
    ) as demo:
        with gr.Column(elem_id="app-shell", elem_classes=["app-shell"]):
            gr.HTML(
                """<header class="hero">
                  <div class="hero-copy">
                    <div class="brand-row">
                      <div class="brand-mark">IE</div>
                      <div><div class="brand-name">FIELDNOTE / AI</div>
                           <div class="brand-sub">Invoice intelligence workspace</div></div>
                    </div>
                    <div class="eyebrow">STRUCTURED DATA, WITHOUT THE BUSYWORK</div>
                    <h1>Make invoice data usable.</h1>
                    <p>Turn GST invoice text into structured fields, then check the result before you use it. Everything runs on this device.</p>
                  </div>
                  <div class="hero-meta">
                    <div class="local-pill"><span class="local-dot"></span> PRIVATE · LOCAL ONLY</div>
                    <div class="model-meta">Qwen3.5-2B&nbsp; · &nbsp;LoRA adapter</div>
                  </div>
                </header>"""
            )

            with gr.Row(elem_classes=["workspace"], equal_height=True):
                with gr.Column(scale=5, min_width=360, elem_classes=["panel"]):
                    gr.HTML(
                        """<div class="panel-title">
                          <div><div class="panel-kicker">01 &nbsp; SOURCE</div>
                               <div class="panel-heading">Invoice text</div>
                               <div class="panel-hint">Paste text copied from an invoice or start with a synthetic example.</div></div>
                          <div class="step-index">01</div>
                        </div>"""
                    )
                    sample_choice = gr.Dropdown(
                        choices=list(SAMPLES),
                        value=list(SAMPLES)[0],
                        label="Try a sample",
                        show_label=True,
                        elem_classes=["sample-select"],
                    )
                    with gr.Row():
                        load_button = gr.Button("Load example", size="sm")
                        clear_button = gr.Button("Clear", size="sm", elem_id="clear-button")
                    invoice = gr.Textbox(
                        value=SAMPLES["Single item · standard GST"],
                        label="",
                        show_label=False,
                        lines=18,
                        max_lines=24,
                        max_length=MAX_INPUT_CHARS,
                        elem_id="invoice-input",
                        placeholder="Paste invoice text here…",
                        autoscroll=False,
                    )
                    char_count = gr.Markdown(_character_count(SAMPLES["Single item · standard GST"]), elem_classes=["input-foot"])
                    extract_button = gr.Button(
                        "Extract fields  →",
                        variant="primary",
                        size="lg",
                        elem_id="extract-button",
                    )
                    gr.HTML(
                        '<div class="input-foot"><span>Plain text only · Images and PDFs are not processed</span>'
                        '<span>Max 16,000 characters</span></div>'
                    )

                with gr.Column(scale=6, min_width=420, elem_classes=["panel", "right-panel"]):
                    gr.HTML(
                        """<div class="panel-title">
                          <div><div class="panel-kicker">02 &nbsp; RESULT</div>
                               <div class="panel-heading">Structured extraction</div>
                               <div class="panel-hint">Schema and arithmetic checks help spot issues; always review the source.</div></div>
                          <div class="step-index">02</div>
                        </div>"""
                    )
                    status = gr.HTML(EMPTY_STATUS, elem_id="result-status")
                    output = gr.JSON(
                        value=None,
                        label="",
                        show_label=False,
                        open=True,
                        buttons=["copy"],
                        height=450,
                        elem_id="result-json",
                    )
                    gr.HTML(
                        '<div class="input-foot"><span>JSON can be copied from the result panel</span>'
                        '<span>Review before business use</span></div>'
                    )

            gr.HTML(
                """<div class="footer">
                  <span><strong>FIELDNOTE / AI</strong> &nbsp; · &nbsp; Synthetic invoice extraction demo</span>
                  <span>Loopback API &nbsp; 127.0.0.1:8000 &nbsp; · &nbsp; No hosted inference</span>
                </div>"""
            )

        load_button.click(
            lambda name: (*_load_sample(name), None, EMPTY_STATUS),
            inputs=sample_choice, outputs=[invoice, char_count, output, status],
        )
        invoice.input(
            lambda value: (_character_count(value), None, EMPTY_STATUS),
            inputs=invoice, outputs=[char_count, output, status], queue=False,
        )
        controls = [invoice, load_button, clear_button, extract_button]
        def toggle(enabled):
            return [gr.update(interactive=enabled) for _ in controls]

        extract_button.click(
            lambda: (*toggle(False), None, '<div class="notice success">Reading invoice locally…</div>'),
            outputs=[*controls, output, status], queue=False,
        ).then(submit, inputs=invoice, outputs=[output, status]).then(
            lambda: toggle(True), outputs=controls, queue=False,
        )
        clear_button.click(
            lambda: ("", None, EMPTY_STATUS, _character_count("")),
            outputs=[invoice, output, status, char_count],
        )
    return demo


def main() -> None:
    build_app().launch(
        server_name="127.0.0.1",
        share=False,
        inbrowser=False,
        theme=APP_THEME,
        css=APP_CSS,
    )


if __name__ == "__main__":
    main()
