"""Create the made-up Saathi Mart data: SQLite database + help articles. Deterministic (fixed seed).

    python data/generate_data.py            # writes data/saathi_mart.db and data/docs/KB-*.md

Besides ~1,000 random rows there are hand-built "scenario" customers/orders (ids C9xxx / O9xxx) whose
delivery times sit exactly on the rule boundaries relative to REF_AS_OF. The test cases use them.
"""
import random
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from kb_articles import ARTICLES  # noqa: E402

HERE = Path(__file__).parent
IST = timezone(timedelta(hours=5, minutes=30))
REF_AS_OF = datetime(2026, 12, 1, 10, 0, tzinfo=IST)

SCHEMA = """
CREATE TABLE customers(customer_id TEXT PRIMARY KEY, name TEXT NOT NULL, tier TEXT NOT NULL
    CHECK (tier IN ('gold','silver','standard')), tier_valid_until TEXT);
CREATE TABLE orders(order_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    delivered_at TEXT, status TEXT NOT NULL, coupon_inr REAL NOT NULL DEFAULT 0, delivery_fee_inr REAL NOT NULL DEFAULT 0);
CREATE TABLE order_items(order_id TEXT NOT NULL REFERENCES orders(order_id), sku TEXT NOT NULL, name TEXT NOT NULL,
    perishable INTEGER NOT NULL CHECK (perishable IN (0,1)), qty INTEGER NOT NULL, unit_price_inr REAL NOT NULL,
    PRIMARY KEY (order_id, sku));
CREATE TABLE refunds(refund_id TEXT PRIMARY KEY, order_id TEXT NOT NULL REFERENCES orders(order_id),
    amount_inr REAL NOT NULL, created_at TEXT NOT NULL);
CREATE INDEX idx_orders_customer ON orders(customer_id);
CREATE INDEX idx_refunds_order ON refunds(order_id);
"""

# sku: (name, perishable, price)
CATALOG = {
    "MILK-1L": ("Amul Taaza Milk 1L", 1, 68), "PANEER-200G": ("Fresh Paneer 200g", 1, 95),
    "CURD-400G": ("Mother Dairy Curd 400g", 1, 45), "BANANA-DOZ": ("Bananas 1 dozen", 1, 60),
    "BREAD-400G": ("Whole Wheat Bread 400g", 1, 45), "EGGS-12": ("Farm Eggs 12 pack", 1, 96),
    "TOMATO-1KG": ("Tomatoes 1kg", 1, 40), "SPINACH-250G": ("Spinach bunch 250g", 1, 25),
    "ICECREAM-500": ("Vanilla Ice Cream 500ml", 1, 220), "CHEESE-200G": ("Amul Cheese Slices 200g", 1, 125),
    "BUTTER-500G": ("Amul Butter 500g", 1, 285),
    "RICE-5KG": ("Basmati Rice 5kg", 0, 650), "DAL-1KG": ("Toor Dal 1kg", 0, 160),
    "DETERGENT-2KG": ("Surf Excel Detergent 2kg", 0, 420), "SALT-1KG": ("Tata Salt 1kg", 0, 28),
    "OIL-1L": ("Sunflower Oil 1L", 0, 150), "BISCUIT-3PK": ("Parle-G Biscuits 3 pack", 0, 30),
    "TEA-250G": ("Wagh Bakri Tea 250g", 0, 130), "ATTA-5KG": ("Aashirvaad Atta 5kg", 0, 280),
    "SUGAR-1KG": ("Sugar 1kg", 0, 48), "SOAP-4PK": ("Dettol Soap 4 pack", 0, 140),
    "OLIVE-OIL-5L": ("Cold Pressed Olive Oil 5L", 0, 2750), "NOODLES-4PK": ("Maggi Noodles 4 pack", 0, 56),
    "COFFEE-200G": ("Nescafe Coffee 200g", 0, 340), "SHAMPOO-340": ("Shampoo 340ml", 0, 310),
    "JUICE-1L": ("Real Fruit Juice 1L", 0, 110),
}
FIRST = ["Aarav", "Vivaan", "Aditya", "Sai", "Arjun", "Ishaan", "Rohan", "Kabir", "Anaya", "Diya", "Meera", "Sneha",
         "Priya", "Kavya", "Riya", "Isha", "Neha", "Pooja", "Tanvi", "Shruti", "Omkar", "Pratik", "Nikhil", "Gaurav"]
LAST = ["Deshmukh", "Patil", "Kulkarni", "Joshi", "Shinde", "Pawar", "Jadhav", "More", "Gokhale", "Bhosale", "Sathe",
        "Naik", "Apte", "Rane", "Kale", "Chavan", "Kamble", "Gaikwad", "Mehta", "Sharma"]


def iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def ago(**delta) -> datetime:
    return REF_AS_OF - timedelta(**delta)


def add_order(db, oid, cid, delivered_at, items, coupon=0, fee=0, status="delivered"):
    db.execute("INSERT INTO orders VALUES (?,?,?,?,?,?)",
               (oid, cid, iso(delivered_at) if delivered_at else None, status, coupon, fee))
    for sku, qty in items:
        name, perishable, price = CATALOG[sku]
        db.execute("INSERT INTO order_items VALUES (?,?,?,?,?,?)", (oid, sku, name, perishable, qty, price))


def build_scenarios(db):
    """Hand-built cases. Comments show the exact timing relative to REF_AS_OF (2026-12-01 10:00 IST)."""
    cust = [("C9001", "Aarav Deshmukh", "standard", None), ("C9003", "Sneha Joshi", "silver", None),
            ("C9004", "Vikram Shinde", "standard", None), ("C9005", "Meera Kulkarni", "silver", None),
            ("C9006", "Pranav Gokhale", "standard", None), ("C9007", "Kavita Bhosale", "standard", None),
            ("C9008", "Anil Naik", "gold", "2026-12-31"), ("C9009", "Ritu Mehta", "silver", None),
            ("C9010", "Suresh Pawar", "standard", None), ("C9011", "Neha Sathe", "standard", None),
            ("C9012", "Imran Sheikh", "silver", None), ("C9013", "Pooja Rane", "standard", None),
            ("C9014", "Rahul Jadhav", "standard", None), ("C9015", "Shreya Apte", "standard", None),
            ("C9020", "Tushar More", "standard", None), ("C9021", "Gauri Kale", "gold", "2026-11-30")]  # gold, expired
    db.executemany("INSERT INTO customers VALUES (?,?,?,?)", cust)
    add_order(db, "O9001", "C9001", ago(hours=16), [("MILK-1L", 2), ("RICE-5KG", 1)], coupon=50, fee=30)
    add_order(db, "O9003", "C9003", ago(hours=48), [("CURD-400G", 3), ("SALT-1KG", 1)], fee=25)               # exactly 48 h
    add_order(db, "O9004", "C9004", ago(hours=48, minutes=1), [("CURD-400G", 3), ("SALT-1KG", 1)], fee=25)    # 48 h 1 min
    add_order(db, "O9005", "C9005", ago(days=7), [("DETERGENT-2KG", 1), ("DAL-1KG", 1)], fee=30)              # exactly 7 d
    add_order(db, "O9006", "C9006", ago(days=7, minutes=1), [("RICE-5KG", 1), ("SALT-1KG", 1)], fee=30)       # 7 d 1 min
    add_order(db, "O9007", "C9007", ago(hours=22), [("DAL-1KG", 2), ("OIL-1L", 1)], coupon=50, fee=40)
    add_order(db, "O9008", "C9008", ago(hours=20), [("MILK-1L", 1), ("BISCUIT-3PK", 2)], fee=20)
    add_order(db, "O9009", "C9009", ago(hours=30), [("OLIVE-OIL-5L", 2)])
    add_order(db, "O9010", "C9010", ago(hours=10), [("MILK-1L", 1), ("SALT-1KG", 1)], fee=20)
    add_order(db, "O9011", "C9011", ago(hours=5), [("PANEER-200G", 1), ("SUGAR-1KG", 1)], fee=20)
    add_order(db, "O9012", "C9012", ago(hours=14), [("CURD-400G", 1), ("SALT-1KG", 1)], fee=25)
    add_order(db, "O9013", "C9013", ago(days=3), [("SALT-1KG", 1), ("OIL-1L", 1)], fee=30)
    add_order(db, "O9014", "C9014", None, [("MILK-1L", 2), ("BREAD-400G", 1)], fee=20, status="out_for_delivery")
    add_order(db, "O9015", "C9015", ago(days=2), [("RICE-5KG", 1), ("TEA-250G", 1)], fee=30)
    add_order(db, "O9020", "C9020", ago(days=4), [("BANANA-DOZ", 1), ("RICE-5KG", 1)], coupon=40, fee=30)
    add_order(db, "O9021", "C9021", ago(hours=12), [("EGGS-12", 1), ("TEA-250G", 1)], fee=20)
    # older orders that carry the refund history (C9010 has 3 refunds inside 30 days; C9011 has 2 inside + 1 at 31 days)
    history = [("C9010", "O9910", 26, "R9101", 140.0), ("C9010", "O9911", 15, "R9102", 68.0), ("C9010", "O9912", 5, "R9103", 95.0),
               ("C9011", "O9913", 31, "R9104", 120.0), ("C9011", "O9914", 12, "R9105", 85.0), ("C9011", "O9915", 3, "R9106", 45.0)]
    for cid, oid, days, rid, amount in history:
        add_order(db, oid, cid, ago(days=days + 1), [("SOAP-4PK", 1)], fee=0)
        db.execute("INSERT INTO refunds VALUES (?,?,?,?)", (rid, oid, amount, iso(ago(days=days))))
    db.execute("INSERT INTO refunds VALUES (?,?,?,?)", ("R9015", "O9015", 127.5, iso(ago(days=1))))  # for the refund-status case


def build_bulk(db, rng):
    customers = []
    for n in range(1, 151):
        tier = rng.choices(["gold", "silver", "standard"], [0.2, 0.3, 0.5])[0]
        until = None
        if tier == "gold":
            until = iso(REF_AS_OF + timedelta(days=rng.randint(-60, 300)))[:10]
        elif tier == "silver":
            until = iso(REF_AS_OF + timedelta(days=rng.randint(30, 400)))[:10]
        customers.append((f"C{n:04d}", f"{rng.choice(FIRST)} {rng.choice(LAST)}", tier, until))
    db.executemany("INSERT INTO customers VALUES (?,?,?,?)", customers)
    skus = list(CATALOG)
    delivered_orders = []
    for n in range(1001, 1421):
        cid = rng.choice(customers)[0]
        status = rng.choices(["delivered", "cancelled", "out_for_delivery", "placed"], [0.85, 0.07, 0.04, 0.04])[0]
        delivered = ago(hours=rng.randint(1, 24 * 45), minutes=rng.randint(0, 59)) if status == "delivered" else None
        picked = rng.sample(skus, rng.randint(1, 5))
        coupon = rng.choice([0, 0, 0, 20, 50, 100])
        add_order(db, f"O{n}", cid, delivered, [(s, rng.randint(1, 3)) for s in picked],
                  coupon=coupon, fee=rng.choice([0, 20, 25, 30, 40]), status=status)
        if delivered:
            delivered_orders.append((f"O{n}", delivered))
    for n, (oid, delivered) in enumerate(rng.sample(delivered_orders, 80), start=1):
        total = db.execute("SELECT SUM(qty*unit_price_inr) FROM order_items WHERE order_id=?", (oid,)).fetchone()[0]
        created = min(delivered + timedelta(hours=rng.randint(1, 40)), REF_AS_OF)
        db.execute("INSERT INTO refunds VALUES (?,?,?,?)",
                   (f"R{n:04d}", oid, round(total * rng.uniform(0.2, 1.0), 2), iso(created)))


def main():
    db_path = HERE / "saathi_mart.db"
    db_path.unlink(missing_ok=True)
    db = sqlite3.connect(db_path)
    db.executescript(SCHEMA)
    build_bulk(db, random.Random(42))
    build_scenarios(db)
    db.commit()
    counts = {t: db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("customers", "orders", "order_items", "refunds")}
    db.close()
    docs = HERE / "docs"
    docs.mkdir(exist_ok=True)
    for old in docs.glob("KB-*.md"):
        old.unlink()
    for num, lang, category, title, keywords, body in ARTICLES:
        (docs / f"KB-{num:03d}.md").write_text(
            f"# {title}\nCategory: {category}\nLanguage: {lang}\nKeywords: {keywords}\n\n{body}\n", encoding="utf-8")
    print(f"database rows: {counts} (total {sum(counts.values())}); articles: {len(ARTICLES)}")


if __name__ == "__main__":
    main()
