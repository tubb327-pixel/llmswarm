"""Stripe Connect payment rules and persistent, idempotent booking state."""
import json
import re
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlencode, urlparse


SUPPORTED_STRIPE_METHODS = {
    "card",
    "cashapp",
    "paypal",
    "crypto",
}
DIRECT_PAYMENT_HOSTS = (
    "paypal.me",
    "paypal.com",
    "venmo.com",
    "cash.app",
    "cashapp.com",
    "zellepay.com",
    "buy.stripe.com",
    "checkout.stripe.com",
    "crypto.stripe.com",
)
OFF_APP_PAYMENT_INSTRUCTION = re.compile(
    r"\b(?:send|transfer|pay|deposit|bring)\b.{0,80}"
    r"\b(?:venmo|paypal|cash\s*app|cashapp|zelle|bitcoin|crypto|cryptocurrency|cash)\b"
    r"|\b(?:venmo|paypal|cash\s*app|cashapp|zelle|bitcoin|crypto|cryptocurrency|cash)\b.{0,80}"
    r"\b(?:send|transfer|pay|deposit|bring)\b"
    r"|\b(?:call|email|text|message|contact|visit)\b.{0,80}\b(?:pay|send|transfer|deposit)\b"
    r"|\b(?:pay|send|transfer|deposit)\b.{0,80}\b(?:call|email|text|message|contact|visit)\b",
    re.IGNORECASE,
)
OFF_APP_PAYMENT_METHOD = re.compile(
    r"\b(?:venmo|paypal|cash\s*app|cashapp|zelle|bitcoin|crypto|cryptocurrency)\b",
    re.IGNORECASE,
)


def is_direct_payment_url(value):
    try:
        host = (urlparse(str(value or "")).hostname or "").casefold().rstrip(".")
    except ValueError:
        return False
    return any(host == blocked or host.endswith("." + blocked) for blocked in DIRECT_PAYMENT_HOSTS)


def has_off_app_payment_instruction(value):
    value = str(value or "")
    if OFF_APP_PAYMENT_METHOD.search(value) or OFF_APP_PAYMENT_INSTRUCTION.search(value):
        return True
    return any(
        is_direct_payment_url(match.group(0))
        for match in re.finditer(r"https?://[^\s)>\]]+", value, re.IGNORECASE)
    )


def application_fee_cents(amount_cents):
    if not isinstance(amount_cents, int) or amount_cents <= 0:
        raise ValueError("Deposit amount must be a positive number of cents.")
    return (amount_cents * 13 + 50) // 100


def normalize_payment_methods(methods):
    if not isinstance(methods, (list, tuple, set)):
        raise ValueError("Choose one or more supported Stripe payment methods.")
    normalized = sorted(set(methods))
    if not normalized or any(method not in SUPPORTED_STRIPE_METHODS for method in normalized):
        raise ValueError("Choose one or more supported Stripe payment methods.")
    return normalized


def connect_authorization_url(client_id, redirect_uri, state):
    parsed = urlparse(redirect_uri)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Stripe Connect requires a public HTTPS callback URL.")
    if not client_id or not state:
        raise ValueError("Stripe Connect is not configured.")
    params = urlencode({
        "response_type": "code",
        "client_id": client_id,
        "scope": "read_write",
        "redirect_uri": redirect_uri,
        "state": state,
    })
    return f"https://connect.stripe.com/oauth/authorize?{params}"


def checkout_session_parameters(
    *,
    booking_id,
    amount_cents,
    payment_methods,
    public_url,
    customer_email,
):
    methods = normalize_payment_methods(payment_methods)
    fee_cents = application_fee_cents(amount_cents)
    base_url = public_url.rstrip("/")
    parsed = urlparse(base_url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("TatBot must have a public HTTPS URL before accepting deposits.")
    if not booking_id:
        raise ValueError("A booking identifier is required.")
    status_url = f"{base_url}/booking/status?booking_id={booking_id}"
    return {
        "mode": "payment",
        "payment_method_types": methods,
        "line_items": [{
            "price_data": {
                "currency": "usd",
                "product_data": {"name": "Tattoo appointment deposit"},
                "unit_amount": amount_cents,
            },
            "quantity": 1,
        }],
        "payment_intent_data": {
            "application_fee_amount": fee_cents,
            "metadata": {"booking_id": booking_id},
        },
        "metadata": {"booking_id": booking_id},
        "client_reference_id": booking_id,
        "customer_email": customer_email,
        "success_url": status_url,
        "cancel_url": f"{status_url}&cancelled=1",
    }


def payment_is_confirmed(
    *,
    session,
    payment_intent,
    event_account,
    connected_account_id,
    amount_cents,
):
    fee_cents = application_fee_cents(amount_cents)
    if event_account != connected_account_id:
        return False
    if _field(session, "status") != "complete" or _field(session, "payment_status") != "paid":
        return False
    if _field(session, "amount_total") != amount_cents or str(_field(session, "currency", "")).lower() != "usd":
        return False
    if _field(payment_intent, "status") != "succeeded":
        return False
    if _field(payment_intent, "amount") != amount_cents or str(_field(payment_intent, "currency", "")).lower() != "usd":
        return False
    if _field(payment_intent, "application_fee_amount") != fee_cents:
        return False
    session_intent = _field(session, "payment_intent")
    intent_id = _field(payment_intent, "id")
    if _field(session_intent, "id", session_intent) != intent_id:
        return False
    return bool(intent_id)


def _field(value, name, default=None):
    if isinstance(value, dict):
        return value.get(name, default)
    getter = getattr(value, "get", None)
    if callable(getter):
        try:
            return getter(name, default)
        except TypeError:
            pass
    return getattr(value, name, default)


class BookingStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS bookings (
                    booking_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    customer_name TEXT NOT NULL,
                    customer_email TEXT NOT NULL,
                    request_notes TEXT NOT NULL,
                    amount_cents INTEGER NOT NULL,
                    application_fee_cents INTEGER NOT NULL,
                    methods_json TEXT NOT NULL,
                    checkout_session_id TEXT UNIQUE,
                    payment_intent_id TEXT,
                    calendar_event_id TEXT UNIQUE,
                    appointment_start TEXT,
                    appointment_end TEXT,
                    gmail_state TEXT NOT NULL DEFAULT 'pending',
                    gmail_message_id TEXT,
                    sheets_state TEXT NOT NULL DEFAULT 'pending',
                    sheets_updated_range TEXT
                )
            """)
            columns = {
                row[1] for row in connection.execute("PRAGMA table_info(bookings)").fetchall()
            }
            migrations = {
                "calendar_event_id": "TEXT",
                "appointment_start": "TEXT",
                "appointment_end": "TEXT",
                "gmail_state": "TEXT NOT NULL DEFAULT 'pending'",
                "gmail_message_id": "TEXT",
                "sheets_state": "TEXT NOT NULL DEFAULT 'pending'",
                "sheets_updated_range": "TEXT",
            }
            for name, declaration in migrations.items():
                if name not in columns:
                    connection.execute(f"ALTER TABLE bookings ADD COLUMN {name} {declaration}")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS processed_payment_events (
                    event_id TEXT PRIMARY KEY,
                    booking_id TEXT NOT NULL REFERENCES bookings(booking_id)
                )
            """)

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.path, timeout=30)
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def create(self, booking):
        with self._lock, self._connect() as connection:
            connection.execute(
                """INSERT INTO bookings (
                    booking_id, created_at, status, customer_name, customer_email,
                    request_notes, amount_cents, application_fee_cents, methods_json
                ) VALUES (?, ?, 'awaiting_payment', ?, ?, ?, ?, ?, ?)""",
                (
                    booking["booking_id"],
                    booking["created_at"],
                    booking["customer_name"],
                    booking["customer_email"],
                    booking["request_notes"],
                    booking["amount_cents"],
                    booking["application_fee_cents"],
                    json.dumps(booking["payment_methods"]),
                ),
            )

    def set_checkout_session(self, booking_id, session_id):
        with self._lock, self._connect() as connection:
            result = connection.execute(
                """UPDATE bookings SET checkout_session_id = ?
                   WHERE booking_id = ? AND checkout_session_id IS NULL""",
                (session_id, booking_id),
            )
            return result.rowcount == 1

    def mark_checkout_failed(self, booking_id):
        with self._lock, self._connect() as connection:
            connection.execute(
                """UPDATE bookings SET status = 'checkout_failed'
                   WHERE booking_id = ? AND status = 'awaiting_payment'""",
                (booking_id,),
            )

    def claim_google_action(self, booking_id, action, *, retry_failed=False):
        state_column = _google_action_state_column(action)
        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                f"SELECT status, {state_column} FROM bookings WHERE booking_id = ?",
                (booking_id,),
            ).fetchone()
            allowed_states = {"pending"}
            if retry_failed:
                allowed_states.add("failed")
            if not row or row[0] != "confirmed" or row[1] not in allowed_states:
                connection.rollback()
                return False
            connection.execute(
                f"UPDATE bookings SET {state_column} = 'sending' WHERE booking_id = ?",
                (booking_id,),
            )
            return True

    def complete_google_action(self, booking_id, action, state, reference=None):
        state_column, reference_column = _google_action_columns(action)
        valid_states = {"sent", "appended", "failed", "uncertain"}
        if state not in valid_states:
            raise ValueError("Unsupported Google integration action state.")
        expected = "sent" if action == "gmail" else "appended"
        if state not in {expected, "failed", "uncertain"}:
            raise ValueError("Google integration action state does not match its service.")
        with self._lock, self._connect() as connection:
            result = connection.execute(
                f"""UPDATE bookings SET {state_column} = ?, {reference_column} = ?
                    WHERE booking_id = ? AND {state_column} = 'sending'""",
                (state, reference, booking_id),
            )
            return result.rowcount == 1

    def record_calendar_event(self, booking_id, event_id, start, end):
        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """SELECT status, calendar_event_id, appointment_start, appointment_end
                   FROM bookings WHERE booking_id = ?""",
                (booking_id,),
            ).fetchone()
            if not row or row[0] != "confirmed":
                connection.rollback()
                return False
            if row[1]:
                connection.rollback()
                return row[1] == event_id and row[2] == start and row[3] == end
            result = connection.execute(
                """UPDATE bookings SET calendar_event_id = ?, appointment_start = ?, appointment_end = ?
                   WHERE booking_id = ? AND calendar_event_id IS NULL""",
                (event_id, start, end, booking_id),
            )
            return result.rowcount == 1

    def record_payment_event(self, event_id, booking_id, status, payment_intent_id=None):
        if status not in {"confirmed", "payment_failed"}:
            raise ValueError("Unsupported payment state.")
        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            booking = connection.execute(
                "SELECT status FROM bookings WHERE booking_id = ?", (booking_id,)
            ).fetchone()
            if not booking:
                connection.rollback()
                return False
            inserted = connection.execute(
                "INSERT OR IGNORE INTO processed_payment_events (event_id, booking_id) VALUES (?, ?)",
                (event_id, booking_id),
            ).rowcount
            if not inserted:
                connection.rollback()
                return False
            current_status = booking[0]
            if status == "confirmed" or current_status != "confirmed":
                connection.execute(
                    """UPDATE bookings SET status = ?, payment_intent_id = COALESCE(?, payment_intent_id)
                       WHERE booking_id = ?""",
                    (status, payment_intent_id, booking_id),
                )
            return True

    def get(self, booking_id):
        with self._lock, self._connect() as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                "SELECT * FROM bookings WHERE booking_id = ?", (booking_id,)
            ).fetchone()
            return dict(row) if row else None

    def list(self, limit=200):
        with self._lock, self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT * FROM bookings ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(row) for row in rows]

    @staticmethod
    def public_view(record):
        return {
            "booking_id": record["booking_id"],
            "created_at": record["created_at"],
            "status": record["status"],
            "customer_name": record["customer_name"],
            "customer_email": record["customer_email"],
            "request_notes": record["request_notes"],
            "amount_cents": record["amount_cents"],
            "application_fee_cents": record["application_fee_cents"],
            "payment_methods": json.loads(record["methods_json"]),
            "checkout_session_id": record["checkout_session_id"],
            "payment_intent_id": record["payment_intent_id"],
            "calendar_event_id": record["calendar_event_id"],
            "appointment_start": record["appointment_start"],
            "appointment_end": record["appointment_end"],
            "gmail_state": record["gmail_state"],
            "sheets_state": record["sheets_state"],
        }


def _google_action_columns(action):
    if action == "gmail":
        return "gmail_state", "gmail_message_id"
    if action == "sheets":
        return "sheets_state", "sheets_updated_range"
    raise ValueError("Unsupported Google integration action.")


def _google_action_state_column(action):
    return _google_action_columns(action)[0]
