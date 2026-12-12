"""MCP server `refund_policy`: the Saathi Mart refund rules. All numbers are computed here, never by the LLM."""
from pydantic import BaseModel

from . import refund_rules as rules
from .common import check_id, db_connect, friendly_errors, maybe_fail, parse_ts, resolve_as_of
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("refund_policy")


class ItemClaim(BaseModel):
    sku: str
    qty: int | None = None  # leave empty for the full ordered quantity


def _load_order(order_id: str):
    with db_connect() as db:
        order = db.execute("SELECT * FROM orders WHERE order_id = ?", (check_id(order_id, "order_id"),)).fetchone()
        if order is None:
            return None, [], None, 0.0
        items = [dict(r) for r in db.execute(
            "SELECT sku, name, perishable, qty, unit_price_inr FROM order_items WHERE order_id = ?", (order_id,))]
        customer = db.execute("SELECT * FROM customers WHERE customer_id = ?", (order["customer_id"],)).fetchone()
        paid = db.execute("SELECT COALESCE(SUM(amount_inr), 0) FROM refunds WHERE order_id = ?", (order_id,)).fetchone()[0]
    return dict(order), items, (dict(customer) if customer else None), float(paid)


def _claims(items: list[ItemClaim] | None) -> list[dict] | None:
    return [c.model_dump() for c in items] if items else None


@mcp.tool()
@friendly_errors
def check_refund_eligibility(order_id: str, items: list[ItemClaim] | None = None, as_of: str | None = None) -> dict:
    """Is each claimed item still inside its refund window? Perishable: 48 h from delivered_at to as_of,
    other items: 7 days. `items` = the claimed lines (sku, optional qty); leave it empty for the whole order.
    as_of = request time, ISO 8601 (current time only if missing). Also says if the customer is an active
    Gold member (instant wallet refund)."""
    maybe_fail("check_refund_eligibility")
    when = resolve_as_of(as_of)
    order, lines, customer, _ = _load_order(order_id)
    if order is None:
        return {"order_found": False, "order_id": order_id}
    result = rules.check_eligibility(order, lines, _claims(items), when)
    tier = customer["tier"] if customer else None
    until = customer["tier_valid_until"] if customer else None
    return {"order_found": True, "order_id": order_id, "customer_id": order["customer_id"],
            "delivered_at": order["delivered_at"], "as_of": when.isoformat(), **result,
            "tier": tier, "tier_valid_until": until,
            "instant_wallet_refund": rules.instant_wallet_refund(tier, until, when)}


@mcp.tool()
@friendly_errors
def compute_refund_amount(order_id: str, items: list[ItemClaim] | None = None, as_of: str | None = None) -> dict:
    """Exact refund in rupees for the claimed items that are still eligible. The coupon is shared across items
    in proportion to price; the delivery fee is added only when the whole order is refunded. Items outside their
    window are listed under `excluded`. Never refunds more than was paid minus earlier refunds on the order."""
    maybe_fail("compute_refund_amount")
    when = resolve_as_of(as_of)
    order, lines, _, already = _load_order(order_id)
    if order is None:
        return {"order_found": False, "order_id": order_id}
    return {"order_found": True, "order_id": order_id, "as_of": when.isoformat(),
            **rules.compute_refund(order, lines, _claims(items), when, already)}


@mcp.tool()
@friendly_errors
def escalation_check(customer_id: str, amount_inr: float, as_of: str | None = None) -> dict:
    """Must this refund be escalated to a senior agent? Yes when the claim is above Rs 5,000 or when it would be
    the customer's 4th refund in the 30 days before as_of. Call it with the amount from compute_refund_amount."""
    maybe_fail("escalation_check")
    when = resolve_as_of(as_of)
    with db_connect() as db:
        rows = db.execute("SELECT r.refund_id, r.created_at FROM refunds r JOIN orders o ON o.order_id = r.order_id "
                          "WHERE o.customer_id = ?", (check_id(customer_id, "customer_id"),)).fetchall()
    times = [(r["refund_id"], parse_ts(r["created_at"])) for r in rows if r["created_at"]]
    return {"customer_id": customer_id, "amount_inr": amount_inr, "as_of": when.isoformat(),
            **rules.escalation(amount_inr, times, when)}


if __name__ == "__main__":
    mcp.run(transport="stdio")
