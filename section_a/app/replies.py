"""Reply text: the LLM drafts it, but every draft is checked, and a fixed template is used when the check fails
(or when no LLM calls are left). Templates exist in English and Hinglish."""
import re

MAX_WORDS = 100


def words(text: str) -> int:
    return len(text.split())


def trim_to_words(text: str, limit: int = MAX_WORDS) -> str:
    parts = text.split()
    return text.strip() if len(parts) <= limit else " ".join(parts[:limit]).rstrip(",;:") + "..."


def numbers_in(text: str) -> list[float]:
    return [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*\.?\d*", text) if n.replace(",", "").replace(".", "").isdigit()]


def draft_ok(reply: str, facts: dict) -> bool:
    """A draft is accepted only if it is short enough and states the exact refund amount (when there is one)."""
    if not reply or words(reply) > MAX_WORDS:
        return False
    amount = facts.get("refund_amount_inr")
    if amount is not None and not any(abs(n - amount) < 0.01 for n in numbers_in(reply)):
        return False
    return True


def _rs(x: float) -> str:
    return f"Rs {x:,.2f}".replace(".00", "")


def template_reply(situation: str, lang: str, f: dict) -> str:
    hi = lang == "hinglish"
    oid, amount = f.get("order_id") or "your order", f.get("refund_amount_inr")
    wallet = f.get("instant_wallet_refund")
    if situation == "refund_approved":
        if hi:
            extra = "Paisa turant aapke Saathi wallet me aa gaya hai." if wallet else "Paisa 3-5 working din me original payment method par aayega."
            return f"Maaf kijiye, order {oid} me problem hui. Aapka {_rs(amount)} ka refund approve ho gaya hai. {extra}"
        extra = "It is credited instantly to your Saathi wallet." if wallet else "It will reach your original payment method in 3-5 business days."
        return f"Sorry about the problem with order {oid}. Your refund of {_rs(amount)} is approved. {extra}"
    if situation == "refund_escalated":
        if hi:
            return (f"Maaf kijiye, order {oid} me problem hui. Aapka {_rs(amount)} ka refund eligible hai, par is case ko senior agent "
                    "review karenge. 24 ghante me app me update milega.")
        return (f"Sorry about the problem with order {oid}. Your refund of {_rs(amount)} is eligible, but this case needs a senior "
                "agent's review. You will get an update in the app within 24 hours.")
    if situation == "not_eligible":
        why = f.get("not_eligible_reason") or "it is outside the refund window"
        if hi:
            return f"Maaf kijiye, order {oid} ka refund abhi possible nahi hai ({why}). Aur madad ke liye app me Help se baat kijiye."
        return f"Sorry, we cannot refund order {oid} right now: {why}. Please use Help in the app if you need anything else."
    if situation == "refund_status":
        r = f.get("refund_status_text") or "I do not see a refund on this order yet."
        return (f"Order {oid}: {r}" if not hi else f"Order {oid}: {r}")
    if situation == "late_in_transit":
        if hi:
            return f"Aapka order {oid} abhi delivered nahi hua hai. App me live tracking dekhiye; dispatch se pehle ho to aap cancel karke poora refund le sakte hain."
        return f"Your order {oid} has not been delivered yet. Please check live tracking in the app; if it has not been dispatched you can cancel it for a full refund."
    if situation == "info":
        return f.get("kb_answer") or "Please see the help article for details."
    # abstain / unknown
    if hi:
        return "Maaf kijiye, main ise bharosemand tareeke se confirm nahi kar pa raha hoon. Hamare support agent aapse sampark karenge."
    return "Sorry, I cannot confirm this reliably. A support agent will follow up with you."
