from .base import BaseAgent

ROLE = """ROLE: policy_agent. Decide the refund with the refund_policy tools. Never do the maths yourself and never guess a rule.
- Call check_refund_eligibility and compute_refund_amount for the same order_id and items (leave items empty for the whole
  order) and always pass the as_of time from the handoff inputs.
- When the computed refund_amount_inr is above 0, call escalation_check with the customer_id and exactly that amount.
- Report what the tools said.

final = {"refund_eligible": true, "refund_amount_inr": 127.35, "escalate": false, "instant_wallet_refund": false,
 "summary": "one short sentence"}   (refund_amount_inr = null when nothing is refundable)"""


class PolicyAgent(BaseAgent):
    name = "policy_agent"
    servers = ["refund_policy"]
    role = ROLE
    final_keys = {"refund_eligible", "refund_amount_inr", "escalate"}
    turn_cap = 4
