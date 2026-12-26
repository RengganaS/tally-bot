from decimal import Decimal
from typing import Any
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from src.config import DATABASE_URL

pool = ConnectionPool(
    conninfo=DATABASE_URL,
    min_size=1,
    max_size=5,
    timeout=10.0,
    kwargs={"prepare_threshold": None, "row_factory": dict_row}
)

VALID_ACCOUNT_TYPES = {"bank", "ewallet", "cash", "credit"}
VALID_CATEGORY_TYPES = {"income", "expense"}

def get_reference_data() -> tuple[list[str], list[str]]:
    """Fetch current account and category names to ground the LLM prompt."""
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT name FROM accounts ORDER BY id;")
            accounts = [row["name"] for row in cur.fetchall()]

            cur.execute("SELECT name FROM categories ORDER BY id;")
            categories = [row["name"] for row in cur.fetchall()]

    return accounts, categories

def get_all_balances() -> list[dict[str, Any]]:
    """Return all accounts and their current balances."""
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT name, account_type, balance FROM accounts ORDER BY id;")
            return cur.fetchall()

def record_transaction(
        tx_type: str,
        amount: Decimal,
        account_name: str,
        category_name: str,
        note: str,
        raw_message: str,
) -> dict[str, Any]:
    """Atomically insert a transaction and update the corresponding account balance."""
    with pool.connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, name, account_type, balance FROM accounts WHERE LOWER(name) = LOWER(%s);",
                    (account_name,),
                )
                account = cur.fetchone()
                if not account:
                    raise ValueError(f"Unknown account: '{account_name}'")

                delta = amount if tx_type == "income" else -amount
                new_balance = account["balance"] + delta

                if tx_type == "expense" and account["account_type"] != "credit" and new_balance < 0:
                    raise ValueError(
                        f"Insufficient balance in '{account['name']}'. "
                        f"Current: Rp {account['balance']:,.0f}, needed: Rp {amount:,.0f}."
                    )
                
                cur.execute(
                    "SELECT id, name FROM categories WHERE LOWER(name) = LOWER(%s);",
                    (category_name,),
                )
                category = cur.fetchone()
                if not category:
                    cur.execute("SELECT id, name FROM categories WHERE LOWER(name) = 'other';")
                    category = cur.fetchone()

                delta = amount if tx_type == "income" else -amount
                new_balance = account["balance"] + delta

                cur.execute(
                    """
                    INSERT INTO transactions (type, amount, account_id, category_id, note, raw_message)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    RETURNING id, created_at;
                    """,
                    (
                        tx_type,
                        amount,
                        account["id"],
                        category["id"] if category else None,
                        note,
                        raw_message,
                    ),
                )
                tx = cur.fetchone()
                assert tx is not None

                cur.execute(
                    "UPDATE accounts SET balance = %s WHERE id = %s;",
                    (new_balance, account["id"]),
                )

                return {
                    "transaction_id": tx["id"],
                    "type": tx_type,
                    "amount": amount,
                    "account": account["name"],
                    "category": category["name"] if category else "Other",
                    "note": note,
                    "new_balance": new_balance,
                }

def delete_transaction(transaction_id: int) -> dict[str, Any] | None:
    """Undo an income, expense, or transfer by reverting account balance(s) and deleting the row."""
    with pool.connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT t.id, t.type, t.amount, t.account_id, t.to_account_id,
                           a.name AS account_name,
                           a2.name AS to_account_name
                    FROM transactions t
                    JOIN accounts a ON t.account_id = a.id
                    LEFT JOIN accounts a2 ON t.to_account_id = a2.id
                    WHERE t.id = %s;
                    """,
                    (transaction_id,),
                )
                tx = cur.fetchone()
                if not tx:
                    return None

                if tx["type"] == "transfer":
                    cur.execute(
                        "UPDATE accounts SET balance = balance + %s WHERE id = %s RETURNING balance;",
                        (tx["amount"], tx["account_id"]),
                    )
                    restored_src = cur.fetchone()
                    assert restored_src is not None

                    cur.execute(
                        "UPDATE accounts SET balance = balance - %s WHERE id = %s RETURNING balance;",
                        (tx["amount"], tx["to_account_id"]),
                    )
                    restored_dst = cur.fetchone()
                    assert restored_dst is not None

                    cur.execute("DELETE FROM transactions WHERE id = %s;", (transaction_id,))
                    return {
                        "type": "transfer",
                        "amount": tx["amount"],
                        "account": tx["account_name"],
                        "to_account": tx["to_account_name"],
                        "restored_balance": restored_src["balance"],
                        "restored_to_balance": restored_dst["balance"],
                    }

                revert_delta = -tx["amount"] if tx["type"] == "income" else tx["amount"]
                cur.execute(
                    "UPDATE accounts SET balance = balance + %s WHERE id = %s RETURNING balance;",
                    (revert_delta, tx["account_id"]),
                )
                updated_acc = cur.fetchone()
                assert updated_acc is not None

                cur.execute("DELETE FROM transactions WHERE id = %s;", (transaction_id,))

                return {
                    "type": tx["type"],
                    "account": tx["account_name"],
                    "amount": tx["amount"],
                    "restored_balance": updated_acc["balance"],
                }

def get_recent_transactions(limit: int = 5) -> list[dict[str, Any]]:
    """Fetch the N most recent transactions with account and category names."""
    safe_limit = max(1, min(limit, 20))
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT t.id,
                       t.type,
                       t.amount,
                       t.note,
                       t.created_at,
                       a.name AS account_name,
                       a2.name AS to_account_name,
                       c.name AS category_name
                FROM transactions t
                JOIN accounts a ON t.account_id = a.id
                LEFT JOIN accounts a2 ON t.to_account_id = a2.id
                LEFT JOIN categories c ON t.category_id = c.id
                ORDER BY t.created_at DESC, t.id DESC
                LIMIT %s;
                """,
                (safe_limit,),
            )
            return cur.fetchall()

def record_transfer(
        amount: Decimal,
        from_account_name: str,
        to_account_name: str,
        note: str,
        raw_message: str,
) -> dict[str, Any]:
    """Atomically move funds between two accounts without counting as income/expense."""
    if from_account_name.strip().lower() == to_account_name.strip().lower():
        raise ValueError("Source and destination accounts must be different.")

    with pool.connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, name, account_type, balance FROM accounts WHERE LOWER(name) = LOWER(%s);",
                    (from_account_name,),
                )
                src = cur.fetchone()
                if not src:
                    raise ValueError(f"Unknown source account: '{from_account_name}'")

                if src["account_type"] != "credit" and src["balance"] < amount:
                    raise ValueError(
                        f"Insufficient balance in '{src['name']}'. "
                        f"Current: Rp {src['balance']:,.0f}, needed: Rp {amount:,.0f}."
                    )

                cur.execute(
                    "SELECT id, name, balance FROM accounts WHERE LOWER(name) = LOWER(%s);",
                    (to_account_name,),
                )
                dst = cur.fetchone()
                if not dst:
                    raise ValueError(f"Unknown destinations account: '{to_account_name}'")

                new_src_balance = src["balance"] - amount
                new_dst_balance = dst["balance"] + amount

                cur.execute(
                    """
                    INSERT INTO transactions (type, amount, account_id, to_account_id, note, raw_message)
                    VALUES ('transfer', %s, %s, %s, %s, %s)
                    RETURNING id, created_at;
                    """,
                    (amount, src["id"], dst["id"], note, raw_message),
                )
                tx = cur.fetchone()
                assert tx is not None

                cur.execute(
                    "UPDATE accounts SET balance = %s WHERE id = %s;",
                    (new_src_balance, src["id"]),
                )
                cur.execute(
                    "UPDATE accounts SET balance = %s WHERE id = %s;", 
                    (new_dst_balance, dst["id"]),
                )

                return {
                    "transaction_id": tx["id"],
                    "amount": amount,
                    "from_account": src["name"],
                    "to_account": dst["name"],
                    "new_from_balance": new_src_balance,
                    "new_to_balance": new_dst_balance,
                    "note": note,
                }

def create_account(
        name: str,
        account_type: str = "bank",
        initial_balance: Decimal = Decimal("0"),
) -> dict[str, Any]:
    """Create a new financial account if it does not already exists."""
    clean_name = name.strip()
    clean_type = account_type.strip().lower()
    if clean_type not in VALID_ACCOUNT_TYPES:
        clean_type = "bank"

    with pool.connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, name FROM accounts WHERE LOWER(name) = LOWER(%s);",
                    (clean_name,),
                )
                existing = cur.fetchone()
                if existing:
                    raise ValueError(f"Account '{existing['name']}' already exists.")

                cur.execute(
                    """
                    INSERT INTO accounts (name, account_type, balance)
                    VALUES (%s, %s, %s)
                    RETURNING id, name, account_type, balance;
                    """,
                    (clean_name, clean_type, initial_balance),
                )
                acc = cur.fetchone()
                assert acc is not None
                return acc

def create_category(
        name: str, 
        category_type: str = "expense",
) -> dict[str, Any]:
    """Create a new income or expense category if it does not already exists."""
    clean_name = name.strip()
    clean_type = category_type.strip().lower()
    if clean_type not in VALID_CATEGORY_TYPES:
        clean_type = "expense"

    with pool.connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, name, type FROM categories WHERE LOWER(name) = LOWER(%s);",
                    (clean_name,),
                )
                existing = cur.fetchone()
                if existing:
                    raise ValueError(
                        f"Category '{existing['name']}' ({existing['type']}) already exists."
                    )

                cur.execute(
                    """
                    INSERT INTO categories (name, type)
                    VALUES (%s, %s)
                    RETURNING id, name, type;
                    """,
                    (clean_name, clean_type)
                )
                cat = cur.fetchone()
                assert cat is not None
                return cat

def create_category_and_reassign(
        transaction_id: int,
        category_name: str,
        category_type: str = "expense",
) -> dict[str, Any] | None:
    """Create category if missing and reassign an existing transaction to it."""
    clean_name = category_name.strip()
    clean_type = category_type.strip().lower()
    if clean_type not in VALID_CATEGORY_TYPES:
        clean_type = "expense"

    with pool.connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, type FROM transactions WHERE id = %s;",
                    (transaction_id,),
                )
                tx = cur.fetchone()
                if not tx:
                    return None

                cur.execute(
                    "SELECT id, name FROM categories WHERE LOWER(name) = LOWER(%s);",
                    (clean_name,),
                )
                cat = cur.fetchone()
                if not cat:
                    cur.execute(
                        """
                        INSERT INTO categories (name, type)
                        VALUES (%s, %s)
                        RETURNING id, name;
                        """,
                        (clean_name, clean_type),
                    )
                    cat = cur.fetchone()
                    assert cat is not None

                cur.execute(
                    "UPDATE transactions SET category_id = %s WHERE id = %s;",
                    (cat["id"], transaction_id),
                )
                return {"transaction_id": transaction_id, "category": cat["name"]}

def get_monthly_summary(year: int, month: int) -> dict[str, Any]:
    """Return total income, total expense, net cashflow, and category breakdown for a WIB calendar month."""
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT type, COALESCE(SUM(amount), 0) AS total
                FROM transactions
                WHERE EXTRACT(YEAR FROM (created_at AT TIME ZONE 'Asia/Jakarta')) = %s
                  AND EXTRACT(MONTH FROM (created_at AT TIME ZONE 'Asia/Jakarta')) = %s
                  AND type IN ('income', 'expense')
                GROUP BY type;
                """,
                (year, month),
            )

            totals = {"income": Decimal("0"), "expense": Decimal("0")}
            for row in cur.fetchall():
                totals[row["type"]] = row["total"]

            cur.execute(
                """
                SELECT COALESCE(c.name, 'Other') AS category,
                       COUNT(t.id) AS tx_count,
                       SUM(t.amount) AS total
                FROM transactions t
                LEFT JOIN categories c ON t.category_id = c.id
                WHERE EXTRACT(YEAR FROM (t.created_at AT TIME ZONE 'Asia/Jakarta')) = %s
                  AND EXTRACT(MONTH FROM (t.created_at AT TIME ZONE 'Asia/Jakarta')) = %s
                  AND t.type = 'expense'
                GROUP BY COALESCE(c.name, 'Other')
                ORDER BY total DESC;
                """,
                (year, month),
            )
            breakdown = cur.fetchall()

            return {
                "year": year,
                "month": month,
                "total_income": totals["income"],
                "total_expense": totals["expense"],
                "net": totals["income"] - totals["expense"],
                "breakdown": breakdown,
            }

def set_category_budget(category_name: str, monthly_limit: Decimal) -> dict[str, Any]:
    """Lock or update a monthly spending limit, ensuring total locked budgets never exceed total net balance."""
    if monthly_limit <= 0:
        raise ValueError("Budget limit must be greater than 0.")

    with pool.connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, name, type FROM categories WHERE LOWER(name) = LOWER(%s);",
                    (category_name.strip(),),
                )
                cat = cur.fetchone()
                if not cat:
                    raise ValueError(
                        f"Unknown category: '{category_name}'. Create it first with 'tambah kategori {category_name}'."
                    )
                if cat["type"] != "expense":
                    raise ValueError(
                        f"Category '{cat['name']}' is an income category and cannot have a spending budget."
                    )

                # 1. Calculate total real money across all accounts (excluding credit debt)
                cur.execute(
                    "SELECT COALESCE(SUM(balance), 0) AS total_cash FROM accounts WHERE account_type != 'credit';"
                )
                total_cash_row = cur.fetchone()
                total_cash: Decimal = total_cash_row["total_cash"] if total_cash_row else Decimal("0")

                # 2. Sum all OTHER locked budgets (excluding this category in case we are updating it)
                cur.execute(
                    "SELECT COALESCE(SUM(monthly_limit), 0) AS other_locked FROM category_budgets WHERE category_id != %s;",
                    (cat["id"],),
                )
                other_row = cur.fetchone()
                other_locked: Decimal = other_row["other_locked"] if other_row else Decimal("0")

                available_to_lock = total_cash - other_locked
                if monthly_limit > available_to_lock:
                    raise ValueError(
                        f"Insufficient unallocated balance! "
                        f"Total balance: Rp {total_cash:,.0f} | Already locked in other categories: Rp {other_locked:,.0f} | "
                        f"Available to lock: Rp {max(Decimal('0'), available_to_lock):,.0f} (requested: Rp {monthly_limit:,.0f})."
                    )

                cur.execute(
                    """
                    INSERT INTO category_budgets (category_id, monthly_limit, updated_at)
                    VALUES (%s, %s, NOW())
                    ON CONFLICT (category_id)
                    DO UPDATE SET monthly_limit = EXCLUDED.monthly_limit, updated_at = NOW();
                    """,
                    (cat["id"], monthly_limit),
                )
                canonical_name = cat["name"]

    status = get_category_budget_status(canonical_name)
    assert status is not None
    return status


def get_category_budget_status(category_name: str) -> dict[str, Any] | None:
    """Return spent, limit, and remaining balance for a budgeted category in the current WIB month."""
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT c.name AS category,
                       cb.monthly_limit,
                       COALESCE((
                           SELECT SUM(t.amount)
                           FROM transactions t
                           WHERE t.category_id = c.id
                             AND t.type = 'expense'
                             AND DATE_TRUNC('month', t.created_at AT TIME ZONE 'Asia/Jakarta')
                                 = DATE_TRUNC('month', NOW() AT TIME ZONE 'Asia/Jakarta')
                       ), 0) AS spent
                FROM category_budgets cb
                JOIN categories c ON cb.category_id = c.id
                WHERE LOWER(c.name) = LOWER(%s);
                """,
                (category_name.strip(),),
            )
            row = cur.fetchone()
            if not row:
                return None

            remaining = row["monthly_limit"] - row["spent"]
            pct_used = float((row["spent"] / row["monthly_limit"]) * 100)
            return {
                "category": row["category"],
                "limit": row["monthly_limit"],
                "spent": row["spent"],
                "remaining": remaining,
                "pct_used": pct_used,
            }


def get_all_budgets_status() -> list[dict[str, Any]]:
    """Return current WIB month budget status for all locked categories."""
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT c.name AS category,
                       cb.monthly_limit,
                       COALESCE((
                           SELECT SUM(t.amount)
                           FROM transactions t
                           WHERE t.category_id = c.id
                             AND t.type = 'expense'
                             AND DATE_TRUNC('month', t.created_at AT TIME ZONE 'Asia/Jakarta')
                                 = DATE_TRUNC('month', NOW() AT TIME ZONE 'Asia/Jakarta')
                       ), 0) AS spent
                FROM category_budgets cb
                JOIN categories c ON cb.category_id = c.id
                ORDER BY c.name;
                """
            )
            results: list[dict[str, Any]] = []
            for row in cur.fetchall():
                remaining = row["monthly_limit"] - row["spent"]
                pct_used = float((row["spent"] / row["monthly_limit"]) * 100)
                results.append(
                    {
                        "category": row["category"],
                        "limit": row["monthly_limit"],
                        "spent": row["spent"],
                        "remaining": remaining,
                        "pct_used": pct_used,
                    }
                )
            return results