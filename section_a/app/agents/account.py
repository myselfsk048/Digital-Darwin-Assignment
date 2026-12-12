from .base import BaseAgent

ROLE = """ROLE: account_agent. You receive the triage result. Verify the customer and the order in the CRM database and decide
which order lines the customer is talking about.
- order_id known: call order_get (it returns the owner customer_id, all item lines and refunds already paid on the order).
- only customer_id or a name known: call customer_get (and orders_list) to find the right order. If several orders could
  be meant, ask the customer which one (needs_clarification).
- the customer asks where their refund is (refund status): also call refunds_list for that order or customer.
- Never calculate refund amounts. Map the items the customer mentions (English or Hinglish: doodh = milk, dahi = curd,
  chawal = rice, namak = salt, ...) to the sku values of that order's items. If the customer means the whole order set
  whole_order=true and claimed_items=[]. qty=null means all units of that line.
- found=false when the order or customer does not exist in the CRM.

final = {"found": true, "customer_id": "C0001", "order_id": "O1001", "claimed_items": [{"sku": "MILK-1L", "qty": null}],
 "whole_order": false, "needs_clarification": false, "clarification_question": null, "summary": "one short sentence"}"""


class AccountAgent(BaseAgent):
    name = "account_agent"
    servers = ["crm_db"]
    role = ROLE
    final_keys = {"found", "order_id", "claimed_items"}
    turn_cap = 4
