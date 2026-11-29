"""
agent.py
========

The conversational agent for the AI Inventory & Replenishment Planner.

How it works (tool calling):

    user question
         |
         v
    Gemini LLM  --decides-->  which tool to call, with which inputs
         |                            |
         |                            v
         |                  Python tool (InventoryTools) runs the
         |                  embedded model in inventory_model.py
         |                            |
         |   <------ JSON result -----+
         v
    Gemini explains the result in plain language

The LLM never calculates numbers. Every figure comes from a tool result.

Two modes, clearly labelled in the app:
    * "AI agent (Gemini)"  - used when a GEMINI_API_KEY is configured.
    * "Offline mode"       - rule-based fallback with NO language model. It
                             calls the same tools, but understands only simple
                             phrasings. It exists so the app still works
                             without an API key; it is not an AI agent.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import pandas as pd

import inventory_model as model
import knowledge

MODEL_VERSION = model.MODEL_VERSION   # app.py reloads modules if these differ
DEFAULT_MODEL = "gemini-3.5-flash-lite"
MAX_TOOL_ROUNDS = 6          # safety limit on tool calls per question
HISTORY_TURNS = 10           # how many earlier messages the LLM sees


# ======================================================================
# 1. TOOLS: thin wrappers that call the embedded model and return JSON
# ======================================================================

def _r(value, digits=2):
    """Round floats for readable tool output; leave other types alone."""
    if isinstance(value, float):
        return round(value, digits)
    return value


def _product_row(row: pd.Series) -> dict:
    return {
        "product_id": row["Product_ID"],
        "name": row["Name"],
        "product_type": row["Product_Type"],
        "colour": row["Colour"],
        "current_stock": int(row["Current_Stock"]),
        "reorder_point": int(row["ROP"]),
        "eoq": int(row["EOQ"]),
        "status": row["Status"],
        "recommended_order_units": int(row["Order_Quantity"]),
        "daily_demand_forecast": _r(float(row["Daily_Demand"]), 3),
        "days_of_cover": None if pd.isna(row["Days_of_Cover"]) else float(row["Days_of_Cover"]),
    }


class InventoryTools:
    """Holds the product data and the current assumptions, and exposes the
    functions the agent may call. Each method returns a JSON-safe dict."""

    def __init__(self, base: pd.DataFrame, assumptions: model.Assumptions,
                 data_note: str | None = None, knowledge_base=None):
        self.base = base
        self.assumptions = assumptions
        # None = the built-in H&M sample; otherwise a note about uploaded data.
        self.data_note = data_note
        # Searchable documents (RAG): the built-in guide plus any uploaded documents.
        self.knowledge_base = knowledge_base

    # -- helpers --------------------------------------------------------
    @property
    def plan(self) -> pd.DataFrame:
        return model.calculate_plan(self.base, self.assumptions)

    def _assumption_notes(self, a: model.Assumptions | None = None) -> dict:
        a = a or self.assumptions
        if self.data_note:
            return {**a.to_dict(), "notes": (
                f"{self.data_note} Ordering cost, holding cost and lead time are assumptions "
                "the user can change. Demand forecast model: "
                f"{model.FORECAST_MODEL_NAMES[a.forecast_model]} "
                f"(moving-average window {a.sma_window} days).")}
        return {
            **a.to_dict(),
            "notes": (
                "Ordering cost, holding cost and lead time are sample assumptions, "
                "not real H&M figures. Current stock is simulated because the H&M "
                "dataset has no inventory data. Demand forecast model: "
                f"{model.FORECAST_MODEL_NAMES[a.forecast_model]} "
                f"(moving-average window {a.sma_window} days), from real H&M daily sales "
                "(one year, 2019-09-24 to 2020-09-22)."
            ),
        }

    # -- tools ----------------------------------------------------------
    def get_assumptions(self) -> dict:
        return self._assumption_notes()

    def get_inventory_summary(self) -> dict:
        return {
            "summary": model.summarize(self.plan),
            "assumptions": self.assumptions.to_dict(),
        }

    def list_products(self, status: str = "all") -> dict:
        plan = self.plan
        status_map = {"all": None, "reorder": "Reorder", "sufficient": "Sufficient Stock"}
        key = (status or "all").strip().lower()
        if key not in status_map:
            return {"error": "status must be 'all', 'reorder' or 'sufficient'."}
        if status_map[key]:
            plan = plan[plan["Status"] == status_map[key]]
        return {
            "status_filter": key,
            "count": int(len(plan)),
            "total_recommended_order_units": int(plan["Order_Quantity"].sum()),
            "products": [_product_row(r) for _, r in plan.iterrows()],
        }

    def get_product_details(self, product_id: str) -> dict:
        plan = self.plan
        pid = model.find_product(plan, product_id)
        row = plan[plan["Product_ID"] == pid].iloc[0]
        a = self.assumptions

        # Annual cost of the EOQ policy, split into its two parts.
        orders_per_year = row["Annual_Demand"] / row["EOQ"] if row["EOQ"] > 0 else 0.0
        ordering = orders_per_year * a.ordering_cost
        holding = row["EOQ"] / 2 * a.holding_cost

        lead_time_demand = row["Daily_Demand"] * a.lead_time_days
        details = _product_row(row)
        details.update({
            "description": row["Description"],
            "sma_window_days": a.sma_window,
            "forecast_model": row["Forecast_Model"],
            "sma_forecast_units_per_day": _r(float(row["SMA"]), 3),
            "forecast_mae_units_per_day": _r(float(row["MAE"]), 3),
            "model_comparison_on_holdout": {
                "holdout_period": "last 1/3 of the year (not used to fit either model)",
                f"{a.sma_window}_day_moving_average_mae": _r(float(row[f"HOLD_SMA_{a.sma_window}"]), 3),
                "exponential_smoothing_mae": _r(float(row["HOLD_SES"]), 3),
                "exponential_smoothing_alpha": float(row["SES_ALPHA"]),
                "more_accurate_model": ("exponential smoothing"
                                        if row["HOLD_SES"] < row[f"HOLD_SMA_{a.sma_window}"]
                                        else f"{a.sma_window}-day moving average"),
            },
            "annual_demand": _r(float(row["Annual_Demand"]), 1),
            "safety_stock": float(row["Safety_Stock"]),
            "lead_time_days": a.lead_time_days,
            "units_below_reorder_point": int(row["Shortfall"]),
            "annual_policy_cost": float(row["Annual_Cost"]),
            "annual_ordering_cost": round(ordering, 2),
            "annual_holding_cost": round(holding, 2),
            "calculation_steps": {
                "annual_demand": f"{row['Daily_Demand']:.4f} units/day x 365 = {row['Annual_Demand']:.2f}",
                "eoq": (
                    f"ceil(sqrt(2 x {row['Annual_Demand']:.2f} x {a.ordering_cost:g} / "
                    f"{a.holding_cost:g})) = {int(row['EOQ'])}"
                ),
                "reorder_point": (
                    f"ceil({row['Daily_Demand']:.4f} x {a.lead_time_days:g} days"
                    f" + {row['Safety_Stock']:g} safety stock) "
                    f"= ceil({lead_time_demand + row['Safety_Stock']:.2f}) = {int(row['ROP'])}"
                ),
                "decision_rule": (
                    f"stock {int(row['Current_Stock'])} "
                    f"{'<=' if row['Status'] == 'Reorder' else '>'} ROP {int(row['ROP'])}"
                    f" -> {row['Status']}"
                ),
                "annual_cost": (
                    f"ordering {orders_per_year:.1f} orders/yr x ${a.ordering_cost:g} = ${ordering:,.2f}"
                    f" + holding {int(row['EOQ'])}/2 x ${a.holding_cost:g} = ${holding:,.2f}"
                    f" -> ${row['Annual_Cost']:,.2f} per year"
                ),
            },
        })
        return details

    def prioritize_reorders(self, limit: int = 3) -> dict:
        try:
            limit = int(limit)
        except (TypeError, ValueError):
            return {"error": "limit must be a whole number."}
        limit = max(1, min(limit, 50))
        ranked = model.prioritize(self.plan)
        return {
            "ranking_rule": (
                "Most urgent first: fewest days of stock left (stock / daily demand), "
                "then largest shortfall below the reorder point, then highest demand."
            ),
            "lead_time_days": self.assumptions.lead_time_days,
            "total_needing_reorder": int(len(ranked)),
            "ranked": [
                {**_product_row(r), "units_below_reorder_point": int(r["Shortfall"]), "rank": i + 1}
                for i, (_, r) in enumerate(ranked.head(limit).iterrows())
            ],
        }

    def run_what_if(self, demand_change_pct=None, lead_time_days=None, ordering_cost=None,
                    holding_cost=None, service_level=None, sma_window=None, forecast_model=None, product_id=None) -> dict:
        """Compare the current plan with a hypothetical one. Does NOT change
        the dashboard; use update_assumptions for that."""
        scenario = model.validate_assumptions(
            base=self.assumptions,
            demand_change_pct=demand_change_pct, lead_time_days=lead_time_days,
            ordering_cost=ordering_cost, holding_cost=holding_cost,
            service_level=service_level, sma_window=sma_window,
            forecast_model=forecast_model,
        )
        if scenario == self.assumptions:
            return {"error": "No change given. Ask the user which input to change and by how much."}

        before = self.plan
        after = model.calculate_plan(self.base, scenario)
        diff = model.compare_plans(before, after)

        if product_id:
            pid = model.find_product(before, product_id)
            diff = diff[diff["Product_ID"] == pid]
        changed = diff[
            (diff["ROP_before"] != diff["ROP_after"])
            | (diff["EOQ_before"] != diff["EOQ_after"])
            | diff["Status_Changed"]
        ]

        return {
            "current_assumptions": self.assumptions.to_dict(),
            "scenario_assumptions": scenario.to_dict(),
            "summary_before": model.summarize(before),
            "summary_after": model.summarize(after),
            "products_that_newly_need_reorder": diff.loc[
                diff["Status_Changed"] & (diff["Status_after"] == "Reorder"), "Name"
            ].tolist(),
            "products_no_longer_needing_reorder": diff.loc[
                diff["Status_Changed"] & (diff["Status_after"] != "Reorder"), "Name"
            ].tolist(),
            "changed_products": [
                {k: (v.item() if hasattr(v, "item") else v) for k, v in rec.items()}
                for rec in changed.drop(columns="Status_Changed").to_dict("records")
            ],
            "note": "Hypothetical scenario only. The dashboard was not changed.",
        }

    def update_assumptions(self, demand_change_pct=None, lead_time_days=None, ordering_cost=None,
                           holding_cost=None, service_level=None, sma_window=None, forecast_model=None) -> dict:
        """Permanently change the inputs used by the dashboard and the agent."""
        new = model.validate_assumptions(
            base=self.assumptions,
            demand_change_pct=demand_change_pct, lead_time_days=lead_time_days,
            ordering_cost=ordering_cost, holding_cost=holding_cost,
            service_level=service_level, sma_window=sma_window,
            forecast_model=forecast_model,
        )
        old = self.assumptions
        self.assumptions = new
        return {
            "previous_assumptions": old.to_dict(),
            "new_assumptions": new.to_dict(),
            "new_summary": model.summarize(self.plan),
            "note": "Dashboard recalculated with the new assumptions.",
        }

    def reset_assumptions(self) -> dict:
        self.assumptions = model.DEFAULT_ASSUMPTIONS
        return {"new_assumptions": self.assumptions.to_dict(),
                "new_summary": model.summarize(self.plan),
                "note": "Restored the default assumptions."}

    def search_documents(self, query: str, limit: int = 3) -> dict:
        """RAG retrieval: find the passages in the guide and the user's
        documents that best match the question."""
        if not query or not str(query).strip():
            return {"error": "Give a search query, e.g. 'minimum order' or 'why a 7-day window'."}
        try:
            limit = max(1, min(int(limit), 5))
        except (TypeError, ValueError):
            limit = 3
        if self.knowledge_base is None:
            self.knowledge_base = knowledge.build_knowledge_base(
                include_sample_sections=not self.data_note)
        kb = self.knowledge_base
        hits = kb.search(str(query), limit)
        result = {
            "query": str(query),
            "documents_searched": kb.sources,
            "passages": [{"source": p.source, "section": p.section, "text": p.text,
                          "match_score": round(score, 2)} for p, score in hits],
        }
        result["note"] = ("Answer only from these passages and name the source document. "
                          "Documents do not change the calculations by themselves."
                          if hits else
                          "No passage matches. Tell the user the documents do not cover this.")
        return result

    # -- dispatcher -----------------------------------------------------
    def call(self, name: str, args: dict | None) -> dict:
        """Run a tool by name. Invalid inputs come back as {'error': ...}
        so the agent can ask the user to correct them."""
        func = TOOL_FUNCTIONS.get(name)
        if func is None:
            return {"error": f"Unknown tool '{name}'."}
        try:
            return func(self, **(args or {}))
        except model.InputError as err:
            return {"error": str(err), "needs_user_input": True}
        except TypeError as err:
            return {"error": f"Bad arguments for {name}: {err}"}


TOOL_FUNCTIONS = {
    "get_assumptions": InventoryTools.get_assumptions,
    "get_inventory_summary": InventoryTools.get_inventory_summary,
    "list_products": InventoryTools.list_products,
    "get_product_details": InventoryTools.get_product_details,
    "prioritize_reorders": InventoryTools.prioritize_reorders,
    "run_what_if": InventoryTools.run_what_if,
    "update_assumptions": InventoryTools.update_assumptions,
    "reset_assumptions": InventoryTools.reset_assumptions,
    "search_documents": InventoryTools.search_documents,
}


# JSON-schema descriptions the LLM reads to decide which tool to use.
_ASSUMPTION_PROPS = {
    "demand_change_pct": {"type": "number", "description": "Demand change in percent, e.g. 20 for +20%, -10 for -10%."},
    "lead_time_days": {"type": "number", "description": "Supplier lead time in days (> 0)."},
    "ordering_cost": {"type": "number", "description": "Cost per order placed, in dollars (> 0)."},
    "holding_cost": {"type": "number", "description": "Holding cost per unit per year, in dollars (> 0)."},
    "service_level": {"type": "number", "description": "Safety-stock service level %: one of 0, 90, 95, 97.5, 99. 0 = no safety stock."},
    "sma_window": {"type": "integer", "description": "Days in the moving-average forecast: one of 3, 7, 14, 28."},
    "forecast_model": {"type": "string", "enum": ["sma", "ses", "best"],
                       "description": "Forecast model: 'sma' = moving average, 'ses' = exponential smoothing, "
                                      "'best' = whichever is more accurate for each product."},
}

TOOL_SPECS = [
    {"name": "get_assumptions",
     "description": "Current model assumptions (costs, lead time, demand change, service level) and data limitations.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "get_inventory_summary",
     "description": "Headline totals: products, how many need reorder, units to order, stock on hand, annual cost.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "list_products",
     "description": "List products with stock, reorder point, EOQ, status and order quantity. Filter by status.",
     "parameters": {"type": "object", "properties": {
         "status": {"type": "string", "enum": ["all", "reorder", "sufficient"]}}}},
    {"name": "get_product_details",
     "description": "Full detail for one product, including step-by-step EOQ/ROP calculations and why it does or does not need reordering.",
     "parameters": {"type": "object", "properties": {
         "product_id": {"type": "string", "description": "Product name (or a unique part of it) or H&M article ID, e.g. 'Brit Baby Tee' or '0624486001'"}},
         "required": ["product_id"]}},
    {"name": "prioritize_reorders",
     "description": "Rank products needing reorder by urgency (fewest days of stock left first).",
     "parameters": {"type": "object", "properties": {
         "limit": {"type": "integer", "description": "How many to return. Use 3 unless the user asks for a different number."}}}},
    {"name": "run_what_if",
     "description": "Hypothetical scenario: recompute the plan with changed inputs and compare with the current plan. Does not change the dashboard.",
     "parameters": {"type": "object", "properties": {
         **_ASSUMPTION_PROPS,
         "product_id": {"type": "string", "description": "Optional: focus on one product."}}}},
    {"name": "update_assumptions",
     "description": "Permanently change the assumptions used by the dashboard, only when the user asks to set/change/use new values going forward.",
     "parameters": {"type": "object", "properties": _ASSUMPTION_PROPS}},
    {"name": "reset_assumptions",
     "description": "Restore the default assumptions (S=$50, H=$2, 7-day lead time, no safety stock, no demand change, 7-day moving-average forecast).",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "search_documents",
     "description": "Search the Stock Pilot guide and the user's uploaded documents (e.g. supplier terms, "
                    "store policies) and return the best-matching passages with their source. Use it for "
                    "questions about policies, contracts, suppliers, rules, the data, or how/why the method works.",
     "parameters": {"type": "object", "properties": {
         "query": {"type": "string", "description": "Short search words, e.g. 'minimum order quantity' or 'why 7-day window'."},
         "limit": {"type": "integer", "description": "How many passages to return (1-5). Use 3."}},
         "required": ["query"]}},
]


def system_prompt(data_note: str | None = None) -> str:
    """The system prompt, with the dataset description swapped when the user
    has uploaded their own data."""
    if not data_note:
        return SYSTEM_PROMPT
    head, rest = SYSTEM_PROMPT.split("\n\nYour models", 1)
    return ("You are Stock Pilot, an AI inventory agent that helps a store manager with replenishment.\n"
            f"DATA: {data_note} Ignore any H&M product names; use only the products in the tool results.\n"
            "Users may refer to products by name or part of a name; pass their words to the tools."
            "\n\nYour models" + rest)


SYSTEM_PROMPT = """You are Stock Pilot, an AI inventory agent that helps a store manager with replenishment.
You work with 18 steady-selling H&M clothing products (real product names, e.g.
"Brit Baby Tee", "Pluto RW slacks (1)"), using one year of real H&M daily sales
(2019-09-24 to 2020-09-22, H&M Personalized Fashion Recommendations dataset).
Users may refer to products by name or part of a name; pass their words to the tools.

Your models (run by Python tools, never by you):
- Two demand forecast models (accuracy measured by MAE):
  * Simple Moving Average, 7-day window by default (the default model)
  * Simple Exponential Smoothing, alpha fitted per product
  * "best" picks, per product, the model with the lower error on a hold-out period
  get_product_details gives the forecast model used and both models' hold-out errors.
- Economic Order Quantity: EOQ = sqrt(2DS/H)
- Reorder Point: ROP = daily demand x lead time (+ optional safety stock)
- Rule: reorder EOQ units when current stock <= ROP

STRICT RULES
1. Every number you state must come from a tool result in this conversation.
   Never calculate, estimate, or round numbers yourself. If you need a figure, call a tool.
2. If the user's request is missing a required input, ASK for it instead of guessing.
   Examples: "what if demand increases?" -> ask by what percent.
   "how would a longer lead time affect it?" -> ask how many days.
   An unclear product -> ask which product.
3. If a tool returns an "error", explain the problem in plain words and ask the user
   for a corrected value. Do not retry with a value you made up.
4. Use run_what_if for "what if" questions (dashboard unchanged). Use update_assumptions
   only when the user clearly wants to change the inputs going forward.
5. When you explain a recommendation, say why: compare stock with the reorder point,
   mention days of cover versus lead time, and show the calculation steps the tool gave you.
6. If the user asks about data or limitations, be honest: stock levels are simulated, costs
   and lead time are assumptions, and SMA forecasts can lag sudden demand changes.
   Do not add these caveats to answers that did not ask about them.
7. Be SHORT: you answer in a NARROW chat panel, usually in under 8 lines,
   but ALWAYS answer in at least one full sentence with the number(s) asked for,
   e.g. "You have 3,346 units in stock across 18 products."
   - Lists: ONE line per product with only the 1-2 numbers that matter for the question,
     e.g. "1. **Lucy blouse**: 4.1 days of stock left, order 891 units". No sub-bullets.
   - "Which products should I prioritize?" -> the top 3 only, unless the user asks for more.
   - Give the full calculation only when the user asks "why" or "how" about one product.
   - Answer ONLY what was asked. No extra summary, no follow-up offers or questions,
     no "Recommended Action" line unless the user asks what to do.
     (Exception: when an input is missing or invalid, you MUST still ask for it, rule 2.)
   Always include units. Only use a table if the user asks for one, and then keep it
   to at most 4 short columns. Refer to products by name; show article IDs only if asked.
   Write formulas and calculations in plain text (e.g. "EOQ = sqrt(2 x D x S / H) = 412"),
   never LaTeX or math markup.
8. If the user asks about something outside inventory planning for these products,
   say briefly what you can help with.
9. DOCUMENTS (RAG): for questions about supplier terms, contracts, store policies, rules,
   the data, or how and why the method works, call search_documents first. Answer only
   from the passages it returns and name the source, e.g. "(source: example_supplier_terms.md)".
   If no passage matches, say the documents do not cover it; never guess.
   A document does not change the plan by itself: if it gives a value the models use
   (such as a lead time), say so and offer a what-if with that value.
   A rule the models do not use (such as a minimum order) can be compared with the tool
   results, but say the plan does not apply it automatically."""


# ======================================================================
# 2. REPLY OBJECT shared by both modes
# ======================================================================

@dataclass
class AgentReply:
    text: str
    mode: str                                   # "llm" or "offline"
    tool_calls: list = field(default_factory=list)   # [(name, args, result), ...]
    error: str | None = None


# ======================================================================
# 2b. NUMBER CHECK: does every number in the answer come from the model?
# ======================================================================
# The LLM is told never to calculate. This check proves it, answer by answer:
# every number the agent writes must appear in a Python tool result from
# this conversation (rounding allowed), in the user's own question, or be a
# simple difference of two model results (e.g. "up 914 units").

_NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")
_LIST_MARKER = re.compile(r"(?m)^\s*(?:[-*]\s*)?\**\d{1,2}[.)]\**\s")
_EXAMPLES = re.compile(r"(?i)\b(?:for example|e\.g\.|such as|for instance)\b[^.?!\n)]*")


def _numbers_in_text(text: str) -> list[str]:
    return [m.group(0) for m in _NUMBER.finditer(text)]


def _to_float(token: str) -> float | None:
    try:
        return abs(float(token.replace(",", "")))
    except ValueError:
        return None


def _collect(obj, out: list) -> None:
    """Every number inside a tool result: values, numbers in strings,
    the length of every list (for counts like '9 products'), and
    before-vs-after differences (for 'up 914 units')."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.append(abs(float(obj)))
    elif isinstance(obj, str):
        out.extend(v for v in map(_to_float, _numbers_in_text(obj)) if v is not None)
    elif isinstance(obj, dict):
        for value in obj.values():
            _collect(value, out)
        # Differences between paired values: X_before / X_after ...
        for key, value in obj.items():
            if key.endswith("_before"):
                other = obj.get(key[:-7] + "_after")
                if isinstance(value, (int, float)) and isinstance(other, (int, float)):
                    out.append(abs(float(other) - float(value)))
        # ... and between paired dicts: summary_before/_after, old/new assumptions.
        for a, b in [("summary_before", "summary_after"),
                     ("current_assumptions", "scenario_assumptions"),
                     ("previous_assumptions", "new_assumptions")]:
            if isinstance(obj.get(a), dict) and isinstance(obj.get(b), dict):
                for k, v in obj[a].items():
                    w = obj[b].get(k)
                    if isinstance(v, (int, float)) and isinstance(w, (int, float)):
                        out.append(abs(float(w) - float(v)))
    elif isinstance(obj, (list, tuple)):
        out.append(float(len(obj)))
        for value in obj:
            _collect(value, out)


def verify_numbers(text: str, tool_calls: list, question: str = "",
                   earlier_tool_calls: list | None = None,
                   product_names=()) -> dict | None:
    """Check every number in an answer against the model's results.

    Returns None if the answer contains no numbers, otherwise
    {"checked": n, "unmatched": [...], "examples": [...]} where
    "examples" are unmatched numbers the agent offered as suggestions
    ("for example, 10 or 14 days"), not as results.
    """
    # Ignore product names ("7p Basic Shaftless") and list markers ("1. ").
    clean = text
    for name in sorted(product_names, key=len, reverse=True):
        clean = re.sub(re.escape(name), " ", clean, flags=re.I)
    clean = _LIST_MARKER.sub(" ", clean)
    example_spans = [m.span() for m in _EXAMPLES.finditer(clean)]

    stated = [(m.group(0), m.start()) for m in _NUMBER.finditer(clean)
              if _to_float(m.group(0)) is not None]
    if not stated:
        return None

    known: list[float] = []
    for _, args, result in list(earlier_tool_calls or []) + list(tool_calls or []):
        _collect(args, known)
        _collect(result, known)
    _collect(question, known)
    known_set = set(round(v, 6) for v in known)

    rounded: dict[int, set] = {}          # model values rounded like each stated number
    unmatched, examples = [], []
    for token, pos in stated:
        value = _to_float(token)
        decimals = len(token.split(".")[1]) if "." in token else 0
        if decimals not in rounded:
            rounded[decimals] = {round(k, decimals) for k in known_set}
        if round(value, decimals) in rounded[decimals]:
            continue
        if any(a <= pos < b for a, b in example_spans):
            examples.append(token)        # a suggested value, not a result
        else:
            unmatched.append(token)
    return {"checked": len(stated) - len(examples), "unmatched": unmatched,
            "examples": examples}


# ======================================================================
# 3. LLM AGENT (Google Gemini tool calling)
# ======================================================================

TRANSCRIBE_PROMPT = ("Write down exactly what the speaker says in this recording, in English. "
                     "Return only the spoken words as one plain sentence or question, with no "
                     "notes. If nothing is said, return an empty reply.")


def transcribe_audio(audio_bytes: bytes, api_key: str, model_name: str = DEFAULT_MODEL,
                     mime_type: str = "audio/wav", client=None) -> str:
    """Turn a spoken question into text with Gemini, so it can be asked like a
    typed one. Only transcribes: the answer still comes from the tool-calling
    agent and the Python models."""
    from google.genai import types
    if client is None:
        from google import genai
        client = genai.Client(api_key=api_key)
    if not audio_bytes:
        return ""
    resp = client.models.generate_content(
        model=model_name,
        contents=[types.Part.from_bytes(data=audio_bytes, mime_type=mime_type), TRANSCRIBE_PROMPT],
        config=types.GenerateContentConfig(temperature=0))
    text = (getattr(resp, "text", None) or "").strip().strip('"').strip()
    return " ".join(text.split())


class GeminiAgent:
    """Runs the tool-calling loop with Google Gemini."""

    def __init__(self, api_key: str, model_name: str = DEFAULT_MODEL, client=None,
                 data_note: str | None = None):
        from google.genai import types  # imported here so offline mode needs no SDK
        self.types = types
        if client is None:
            from google import genai
            client = genai.Client(api_key=api_key)
        self.client = client
        self.model_name = model_name
        self.config = types.GenerateContentConfig(
            system_instruction=system_prompt(data_note),
            temperature=0.2,
            tools=[types.Tool(function_declarations=[
                types.FunctionDeclaration(
                    name=s["name"], description=s["description"],
                    parameters_json_schema=s["parameters"],
                ) for s in TOOL_SPECS
            ])],
            # We run tools ourselves so every call is visible and logged.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

    retry_waits = (2, 5)   # seconds to wait before each retry of a busy request

    def _generate(self, contents):
        """One Gemini request. "Busy" errors (429 / 5xx) are usually brief,
        so wait and try again up to len(waits) times before giving up."""
        import time
        waits = self.retry_waits
        for attempt in range(len(waits) + 1):
            try:
                return self.client.models.generate_content(
                    model=self.model_name, contents=contents, config=self.config)
            except Exception as err:
                code = getattr(err, "code", None) or getattr(err, "status_code", None)
                busy = code in (429, 500, 502, 503, 504) or "UNAVAILABLE" in str(err)
                if not busy or attempt == len(waits):
                    raise
                time.sleep(waits[attempt])

    def ask(self, question: str, history: list[dict], tools: InventoryTools) -> AgentReply:
        t = self.types
        recent = list(history[-HISTORY_TURNS:])
        # Gemini expects the conversation to start with a user turn, so drop
        # any leading assistant messages (e.g. the greeting).
        while recent and recent[0]["role"] == "assistant":
            recent.pop(0)
        contents = [
            t.Content(role="model" if m["role"] == "assistant" else "user",
                      parts=[t.Part(text=m["content"])])
            for m in recent
        ]
        contents.append(t.Content(role="user", parts=[t.Part(text=question)]))

        log = []
        retried_empty = False
        for _ in range(MAX_TOOL_ROUNDS):
            response = self._generate(contents)
            calls = response.function_calls or []
            if not calls:
                text = (response.text or "").strip()
                if re.search(r"[A-Za-z0-9]", text):
                    return AgentReply(text=text, mode="llm", tool_calls=log)
                # Empty or junk reply (e.g. just "-"): ask the model once more for words.
                if not retried_empty:
                    retried_empty = True
                    contents.append(response.candidates[0].content)
                    contents.append(t.Content(role="user", parts=[t.Part(
                        text="Please answer my question above in one or two plain sentences, "
                             "using only numbers from the tool results.")]))
                    continue
                return AgentReply(text="Sorry, I couldn't produce an answer. Please rephrase.",
                                  mode="llm", tool_calls=log)

            # Keep the model's turn exactly as returned (includes any thought
            # signatures Gemini needs), then answer every function call.
            contents.append(response.candidates[0].content)
            result_parts = []
            for call in calls:
                args = dict(call.args or {})
                result = tools.call(call.name, args)
                log.append((call.name, args, result))
                result_parts.append(t.Part.from_function_response(
                    name=call.name, response={"result": json.loads(json.dumps(result, default=str))}
                ))
            contents.append(t.Content(role="user", parts=result_parts))

        return AgentReply(text="I needed too many steps for that question. "
                               "Could you ask it in smaller parts?",
                          mode="llm", tool_calls=log)


# ======================================================================
# 4. OFFLINE MODE (rule-based, NO language model)
# ======================================================================

_ARTICLE_ID = re.compile(r"\b0?\d{9}\b")
_PCT = re.compile(r"(-?\d+(?:\.\d+)?)\s*(%|percent)", re.I)
_DAYS = re.compile(r"(\d+(?:\.\d+)?)\s*-?\s*days?", re.I)
_DOC_WORDS = ["polic", "contract", "supplier", "document", "guide", "minimum order",
              "terms", "where does the data", "where is the data", "simulated",
              "why 7", "why a 7", "what is eoq", "what is safety", "what is mae",
              "exponential smoothing", "returns policy"]


def _fmt_products(rows, show_order=True):
    lines = []
    for r in rows:
        line = (f"- **{r['name']}** ({r['product_type']}): "
                f"stock {r['current_stock']}, ROP {r['reorder_point']}")
        if show_order and r["recommended_order_units"]:
            line += f", order **{r['recommended_order_units']}** units"
        lines.append(line)
    return "\n".join(lines)


class OfflineAssistant:
    """Keyword router. Calls the same tools, formats answers with templates.
    It cannot understand free-form language like the LLM agent can."""

    def ask(self, question: str, history: list[dict], tools: InventoryTools) -> AgentReply:
        q = question.lower()
        log = []

        def call(name, **args):
            result = tools.call(name, args)
            log.append((name, args, result))
            return result

        def reply(text):
            return AgentReply(text=text, mode="offline", tool_calls=log)

        product = self._mentioned_product(q, tools)
        pct = _PCT.search(q)
        days = _DAYS.search(q)
        what_if = any(w in q for w in ["what if", "what happens", "increase", "decrease",
                                       "drop", "longer", "shorter", "affect", "impact"])

        # What-if scenarios: ask for the missing number instead of guessing.
        if what_if and "demand" in q:
            if not pct:
                return reply("By what percentage should demand change? For example: "
                             "*What if demand increases by 20%?*")
            change = float(pct.group(1))
            if any(w in q for w in ["decrease", "drop", "fall", "lower"]) and change > 0:
                change = -change
            res = call("run_what_if", demand_change_pct=change)
            return reply(self._what_if_text(res, f"demand change of {change:+g}%"))

        if what_if and "lead time" in q:
            if not days:
                return reply("What lead time should I test, in days? For example: "
                             "*What if lead time is 14 days?*")
            res = call("run_what_if", lead_time_days=float(days.group(1)))
            return reply(self._what_if_text(res, f"lead time of {days.group(1)} days"))

        if product:
            res = call("get_product_details", product_id=product)
            if "error" in res:
                return reply(res["error"])
            steps = res["calculation_steps"]
            return reply(
                f"**{res['name']}** ({res['product_type']}, {res['colour']}): "
                f"**{res['status']}**\n\n"
                f"- Forecast demand: {res['daily_demand_forecast']} units/day "
                f"({res['forecast_model']})\n"
                f"- Current stock: {res['current_stock']} units, about "
                f"{res['days_of_cover']} days of cover vs a {res['lead_time_days']:g}-day lead time\n"
                f"- Reorder point: {steps['reorder_point']}\n"
                f"- EOQ: {steps['eoq']}\n"
                f"- Decision: {steps['decision_rule']}\n"
                f"- Recommended order: **{res['recommended_order_units']} units**"
            )

        if any(w in q for w in _DOC_WORDS):
            res = call("search_documents", query=question, limit=1)
            if not res.get("passages"):
                return reply("I couldn't find that in the documents ("
                             + ", ".join(res.get("documents_searched", [])) + ").")
            return reply("**From the documents:**\n\n" + "\n\n".join(
                f"> {p['text']}\n\n*Source: {p['source']}, {p['section']}*"
                for p in res["passages"]))

        if any(w in q for w in ["priorit", "urgent", "first", "most critical"]):
            res = call("prioritize_reorders", limit=3)
            lines = "\n".join(
                f"{r['rank']}. **{r['name']}**: {r['days_of_cover']} days of cover, "
                f"{r['units_below_reorder_point']} units below ROP, order {r['recommended_order_units']}"
                for r in res["ranked"]
            )
            return reply(f"**Top reorder priorities** ({res['total_needing_reorder']} need reordering):\n\n"
                         f"{lines}\n\n*{res['ranking_rule']}*")

        if any(w in q for w in ["in stock", "sufficient", "enough stock", "well stocked"]):
            res = call("list_products", status="sufficient")
            return reply(f"**{res['count']} products have sufficient stock:**\n\n"
                         + _fmt_products(res["products"], show_order=False))

        if any(w in q for w in ["reorder", "restock", "replenish", "order", "low stock"]):
            res = call("list_products", status="reorder")
            return reply(f"**{res['count']} products need reordering**, "
                         f"{res['total_recommended_order_units']:,} units in total:\n\n"
                         + _fmt_products(res["products"]))

        if any(w in q for w in ["assumption", "cost", "lead time", "how do you calculate", "formula"]):
            res = call("get_assumptions")
            return reply(
                f"**Current assumptions**\n\n- Ordering cost S: ${res['ordering_cost']:g} per order\n"
                f"- Holding cost H: ${res['holding_cost']:g} per unit per year\n"
                f"- Lead time L: {res['lead_time_days']:g} days\n"
                f"- Demand change: {res['demand_change_pct']:+g}%\n"
                f"- Safety stock service level: {res['service_level']:g}%\n\n{res['notes']}")

        if any(w in q for w in ["summary", "overview", "status", "inventory", "stock"]):
            s = call("get_inventory_summary")["summary"]
            return reply(f"**Inventory summary**\n\n- Products: {s['products']}\n"
                         f"- Need reorder: {s['need_reorder']}\n- Sufficient stock: {s['sufficient_stock']}\n"
                         f"- Units to order: {s['recommended_order_units']:,}\n"
                         f"- Units on hand: {s['current_units_on_hand']:,}")

        return reply(
            "Offline mode only understands simple questions. Try:\n\n"
            "- Which products need to be reordered?\n- Which products should I prioritize?\n"
            "- Why does Lucy blouse need replenishment?\n- What if demand increases by 20%?\n"
            "- What if lead time is 14 days?\n- What products are in stock?\n"
            "- What does the supplier contract say about minimum orders?")

    @staticmethod
    def _mentioned_product(q: str, tools: InventoryTools) -> str | None:
        """Find a product named in the question: an article ID, the full
        product name, or its first word plus at least one more word of it."""
        id_match = _ARTICLE_ID.search(q)
        if id_match:
            return id_match.group(0)
        words_in_q = set(re.findall(r"[a-z0-9]+", q))
        best = []
        for name in tools.base["Name"]:
            lname = name.lower()
            if lname in q:
                return name
            words = re.findall(r"[a-z0-9]+", lname)
            if words and words[0] in words_in_q and len(set(words) & words_in_q) >= 2:
                best.append(name)
        return best[0] if len(best) == 1 else None

    @staticmethod
    def _what_if_text(res: dict, label: str) -> str:
        if "error" in res:
            return res["error"]
        b, a = res["summary_before"], res["summary_after"]
        new = ", ".join(res["products_that_newly_need_reorder"]) or "none"
        gone = ", ".join(res["products_no_longer_needing_reorder"]) or "none"
        return (f"**Scenario: {label}** (dashboard not changed)\n\n"
                f"- Products needing reorder: {b['need_reorder']} → {a['need_reorder']}\n"
                f"- Units to order: {b['recommended_order_units']:,} → {a['recommended_order_units']:,}\n"
                f"- Newly need reorder: {new}\n- No longer need reorder: {gone}\n"
                f"- Products whose ROP or EOQ changed: {len(res['changed_products'])}")
