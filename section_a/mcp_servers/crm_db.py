"""MCP server `crm_db`: read-only access to customers, orders and refunds (SQLite, path in DATA_DB)."""
from mcp.server.mcpserver import MCPServer

from .common import check_id, db_connect, friendly_errors, maybe_fail

mcp = MCPServer("crm_db")


def _rows(cur) -> list[dict]:
    return [dict(r) for r in cur.fetchall()]


@mcp.tool()
@friendly_errors
def customer_get(customer_id: str | None = None, name: str | None = None) -> dict:
    """Look up a customer by customer_id, or by (part of) the name if the id is not known.
    Returns tier and tier_valid_until. If several customers match a name, all are listed as candidates."""
    maybe_fail("customer_get")
    with db_connect() as db:
        if customer_id:
            rows = _rows(db.execute("SELECT * FROM customers WHERE customer_id = ?", (check_id(customer_id, "customer_id"),)))
        elif name and name.strip():
            rows = _rows(db.execute("SELECT * FROM customers WHERE lower(name) LIKE ? LIMIT 5",
                                    (f"%{name.strip().lower()}%",)))
        else:
            return {"found": False, "error": "give customer_id or name"}
    if not rows:
        return {"found": False}
    if len(rows) > 1:
        return {"found": True, "ambiguous": True, "candidates": rows}
    return {"found": True, "customer": rows[0]}


@mcp.tool()
@friendly_errors
def orders_list(customer_id: str, limit: int = 10) -> dict:
    """List a customer's most recent orders (newest delivery first) with item count and totals."""
    maybe_fail("orders_list")
    with db_connect() as db:
        rows = _rows(db.execute(
            """SELECT o.order_id, o.delivered_at, o.status, o.coupon_inr, o.delivery_fee_inr,
                      COUNT(i.sku) AS item_lines,
                      COALESCE(SUM(i.qty * i.unit_price_inr), 0) AS items_total_inr
               FROM orders o LEFT JOIN order_items i ON i.order_id = o.order_id
               WHERE o.customer_id = ? GROUP BY o.order_id
               ORDER BY o.delivered_at IS NULL DESC, o.delivered_at DESC LIMIT ?""",
            (check_id(customer_id, "customer_id"), max(1, min(int(limit), 50)))))
    return {"customer_id": customer_id, "count": len(rows), "orders": rows}


@mcp.tool()
@friendly_errors
def order_get(order_id: str) -> dict:
    """Full detail of one order: owner (customer_id), status, delivered_at, coupon, delivery fee,
    every item line (sku, name, perishable, qty, unit_price_inr) and refunds already paid on it."""
    maybe_fail("order_get")
    with db_connect() as db:
        order = _rows(db.execute("SELECT * FROM orders WHERE order_id = ?", (check_id(order_id, "order_id"),)))
        if not order:
            return {"found": False, "order_id": order_id}
        items = _rows(db.execute("SELECT sku, name, perishable, qty, unit_price_inr FROM order_items "
                                 "WHERE order_id = ? ORDER BY sku", (order_id,)))
        refunds = _rows(db.execute("SELECT refund_id, amount_inr, created_at FROM refunds WHERE order_id = ? "
                                   "ORDER BY created_at", (order_id,)))
    return {"found": True, "order": order[0], "items": items, "refunds": refunds}


@mcp.tool()
@friendly_errors
def refunds_list(customer_id: str | None = None, order_id: str | None = None, limit: int = 20) -> dict:
    """List refunds (newest first) for a customer_id or for one order_id. At least one is required."""
    maybe_fail("refunds_list")
    if not customer_id and not order_id:
        return {"error": "give customer_id or order_id", "refunds": []}
    sql = ("SELECT r.refund_id, r.order_id, o.customer_id, r.amount_inr, r.created_at "
           "FROM refunds r JOIN orders o ON o.order_id = r.order_id WHERE 1=1")
    args: list = []
    if customer_id:
        sql += " AND o.customer_id = ?"
        args.append(check_id(customer_id, "customer_id"))
    if order_id:
        sql += " AND r.order_id = ?"
        args.append(check_id(order_id, "order_id"))
    with db_connect() as db:
        rows = _rows(db.execute(sql + " ORDER BY r.created_at DESC LIMIT ?", (*args, max(1, min(int(limit), 100)))))
    return {"count": len(rows), "refunds": rows}


if __name__ == "__main__":
    mcp.run(transport="stdio")
