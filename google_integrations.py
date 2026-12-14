"""Narrowly scoped Google Workspace integrations for TatBot."""
import base64
import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from email.policy import SMTP
from pathlib import Path
from urllib.parse import quote, urlparse

from cryptography.fernet import Fernet, InvalidToken


CALENDAR_FREEBUSY_SCOPE = "https://www.googleapis.com/auth/calendar.events.freebusy"
CALENDAR_EVENT_SCOPE = "https://www.googleapis.com/auth/calendar.events.owned"
DRIVE_FILE_SCOPE = "https://www.googleapis.com/auth/drive.file"
GMAIL_SEND_SCOPE = "https://www.googleapis.com/auth/gmail.send"
CONTACTS_READONLY_SCOPE = "https://www.googleapis.com/auth/contacts.readonly"
GOOGLE_SERVICE_SCOPES = (
    CALENDAR_FREEBUSY_SCOPE,
    CALENDAR_EVENT_SCOPE,
    DRIVE_FILE_SCOPE,
    GMAIL_SEND_SCOPE,
    CONTACTS_READONLY_SCOPE,
)

GOOGLE_DOC_MIME = "application/vnd.google-apps.document"
GOOGLE_SHEET_MIME = "application/vnd.google-apps.spreadsheet"
CALENDAR_FREEBUSY_URL = "https://www.googleapis.com/calendar/v3/freeBusy"
CALENDAR_EVENTS_URL = "https://www.googleapis.com/calendar/v3/calendars/primary/events"
DRIVE_FILES_URL = "https://www.googleapis.com/drive/v3/files"
DOCS_URL = "https://docs.googleapis.com/v1/documents"
SHEETS_URL = "https://sheets.googleapis.com/v4/spreadsheets"
GMAIL_SEND_URL = "https://gmail.googleapis.com/gmail/v1/users/me/messages/send"
PEOPLE_SEARCH_URL = "https://people.googleapis.com/v1/people:searchContacts"
MAX_SELECTED_DOCS = 10
MAX_DOC_CONTEXT_CHARS = 16000


class GoogleIntegrationAPIError(Exception):
    def __init__(self, service, status_code):
        self.service = service
        self.status_code = status_code
        super().__init__(f"Google {service} API returned HTTP {status_code}.")


class GoogleIntegrationStoreError(Exception):
    pass


class CalendarEventConflict(Exception):
    pass


class EncryptedGoogleStore:
    def __init__(self, path, key):
        self.path = Path(path)
        try:
            self._fernet = Fernet(key.encode("ascii") if isinstance(key, str) else key)
        except (TypeError, ValueError) as error:
            raise GoogleIntegrationStoreError("Invalid Google integration encryption key.") from error

    def load(self):
        if not self.path.exists():
            return _empty_store()
        try:
            plaintext = self._fernet.decrypt(self.path.read_bytes())
            value = json.loads(plaintext.decode("utf-8"))
        except (OSError, InvalidToken, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise GoogleIntegrationStoreError("Google integration data could not be decrypted.") from error
        if not isinstance(value, dict):
            raise GoogleIntegrationStoreError("Google integration data has an invalid format.")
        return _normalize_store(value)

    def save(self, value):
        serialized = json.dumps(_normalize_store(value), separators=(",", ":"), ensure_ascii=False)
        encrypted = self._fernet.encrypt(serialized.encode("utf-8"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.path.with_suffix(self.path.suffix + ".tmp")
        try:
            with temporary_path.open("wb") as file:
                file.write(encrypted)
                file.flush()
            try:
                temporary_path.chmod(0o600)
            except OSError:
                pass
            temporary_path.replace(self.path)
            try:
                self.path.chmod(0o600)
            except OSError:
                pass
        except OSError:
            if temporary_path.exists():
                temporary_path.unlink()
            raise

    def delete(self):
        if self.path.exists():
            self.path.unlink()


def _empty_store():
    return {
        "credentials": None,
        "selected_docs": [],
        "selected_sheet": None,
        "gmail_enabled": False,
        "sheets_enabled": False,
    }


def _normalize_store(value):
    credentials = value.get("credentials")
    docs = value.get("selected_docs", [])
    sheet = value.get("selected_sheet")
    if credentials is not None and not isinstance(credentials, dict):
        raise GoogleIntegrationStoreError("Stored Google credentials have an invalid format.")
    if not isinstance(docs, list) or len(docs) > MAX_SELECTED_DOCS:
        raise GoogleIntegrationStoreError("Stored Google document selections are invalid.")
    if sheet is not None and not isinstance(sheet, dict):
        raise GoogleIntegrationStoreError("Stored Google Sheet selection is invalid.")
    return {
        "credentials": credentials,
        "selected_docs": [
            {"id": str(item["id"]), "name": str(item["name"])}
            for item in docs
            if isinstance(item, dict) and item.get("id") and item.get("name")
        ],
        "selected_sheet": (
            {"id": str(sheet["id"]), "name": str(sheet["name"])}
            if isinstance(sheet, dict) and sheet.get("id") and sheet.get("name")
            else None
        ),
        "gmail_enabled": value.get("gmail_enabled") is True,
        "sheets_enabled": value.get("sheets_enabled") is True,
    }


def create_google_services_oauth_flow(client_id, client_secret, redirect_uri, state=None):
    parsed = urlparse(str(redirect_uri or ""))
    if (
        not client_id
        or not client_secret
        or parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
    ):
        raise ValueError("Google integrations require server credentials and a public HTTPS callback URL.")
    from google_auth_oauthlib.flow import Flow

    client_config = {
        "web": {
            "client_id": client_id,
            "client_secret": client_secret,
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": [redirect_uri],
        }
    }
    return Flow.from_client_config(
        client_config,
        scopes=list(GOOGLE_SERVICE_SCOPES),
        state=state,
        redirect_uri=redirect_uri,
    )


def credentials_payload(credentials):
    scopes = getattr(credentials, "granted_scopes", None) or getattr(credentials, "scopes", None) or ()
    if set(scopes) != set(GOOGLE_SERVICE_SCOPES):
        raise ValueError("Google did not grant exactly the requested TatBot service scopes.")
    if not getattr(credentials, "refresh_token", None):
        raise ValueError("Google did not issue a refresh token; reconnect using the consent screen.")
    return json.loads(credentials.to_json())


def load_google_credentials(store):
    data = store.load()
    credential_info = data.get("credentials")
    if not credential_info:
        return None, data
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    credentials = Credentials.from_authorized_user_info(
        credential_info,
        scopes=list(GOOGLE_SERVICE_SCOPES),
    )
    if not credentials.has_scopes(GOOGLE_SERVICE_SCOPES):
        raise GoogleIntegrationStoreError("Stored Google credentials do not contain the approved scopes.")
    if not credentials.refresh_token:
        raise GoogleIntegrationStoreError("Stored Google connection has no refresh token; reconnect it.")
    if not credentials.valid:
        credentials.refresh(Request())
        data["credentials"] = json.loads(credentials.to_json())
        store.save(data)
    return credentials, data


def calendar_interval(start_value, end_value, *, require_future=False, now=None):
    start = _parse_datetime(start_value)
    end = _parse_datetime(end_value)
    if start >= end:
        raise ValueError("Appointment end must be after its start.")
    if end - start > timedelta(hours=24):
        raise ValueError("Appointment duration cannot exceed 24 hours.")
    if require_future and start <= (now or datetime.now(timezone.utc)):
        raise ValueError("Appointment must start in the future.")
    return start, end


def query_calendar_freebusy(session, start_value, end_value):
    start, end = calendar_interval(start_value, end_value)
    response = session.post(
        CALENDAR_FREEBUSY_URL,
        json={
            "timeMin": start.isoformat(),
            "timeMax": end.isoformat(),
            "items": [{"id": "primary"}],
        },
        timeout=20,
    )
    payload = _response_json(response, "Calendar")
    calendar = payload.get("calendars", {}).get("primary")
    if not isinstance(calendar, dict):
        raise ValueError("Google did not return availability for the primary calendar.")
    if calendar.get("errors"):
        raise ValueError("Google could not verify availability for the primary calendar.")
    busy = calendar.get("busy", [])
    if not isinstance(busy, list):
        raise ValueError("Google returned invalid calendar availability.")
    result = []
    for interval in busy:
        if not isinstance(interval, dict) or not interval.get("start") or not interval.get("end"):
            raise ValueError("Google returned an invalid busy interval.")
        busy_start, busy_end = calendar_interval(interval["start"], interval["end"])
        result.append({"start": busy_start.isoformat(), "end": busy_end.isoformat()})
    return result


def calendar_event_payload(booking_id, customer_name, start_value, end_value):
    start, end = calendar_interval(start_value, end_value, require_future=True)
    event_id = "t" + hashlib.sha256(str(booking_id).encode("utf-8")).hexdigest()[:32]
    return {
        "id": event_id,
        "summary": f"TatBot appointment - {str(customer_name).strip()[:120]}",
        "description": f"Private TatBot appointment for paid booking {booking_id}.",
        "start": {"dateTime": start.isoformat()},
        "end": {"dateTime": end.isoformat()},
        "visibility": "private",
        "transparency": "opaque",
        "extendedProperties": {"private": {"tatbotBookingId": str(booking_id)}},
    }


def create_calendar_event(session, booking_id, customer_name, start_value, end_value):
    event = calendar_event_payload(booking_id, customer_name, start_value, end_value)
    event_id = event["id"]
    encoded_id = quote(event_id, safe="")
    response = session.post(CALENDAR_EVENTS_URL, json=event, timeout=20)
    if response.status_code == 409:
        existing_response = session.get(f"{CALENDAR_EVENTS_URL}/{encoded_id}", timeout=20)
        existing = _response_json(existing_response, "Calendar")
        if not _is_matching_tatbot_event(existing, event):
            raise CalendarEventConflict("A different event already uses TatBot's appointment identifier.")
        return event_id
    payload = _response_json(response, "Calendar", expected_statuses=(200, 201))
    if payload.get("id") != event_id:
        raise ValueError("Google did not confirm the TatBot appointment event.")
    return event_id


def validate_selected_drive_file(session, file_id, expected_mime):
    file_id = str(file_id or "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{5,256}", file_id):
        raise ValueError("Google Picker returned an invalid file ID.")
    response = session.get(
        f"{DRIVE_FILES_URL}/{quote(file_id, safe='')}",
        params={"fields": "id,name,mimeType"},
        timeout=20,
    )
    payload = _response_json(response, "Drive")
    if payload.get("id") != file_id or payload.get("mimeType") != expected_mime:
        raise ValueError("The selected Google file is not an allowed document type.")
    name = str(payload.get("name") or "").strip()
    if not name or len(name) > 200:
        raise ValueError("Google returned an invalid selected file name.")
    return {"id": file_id, "name": name}


def fetch_selected_documents(session, selected_docs):
    if not isinstance(selected_docs, list) or len(selected_docs) > MAX_SELECTED_DOCS:
        raise ValueError("Select no more than ten Google Docs.")
    documents = []
    remaining = MAX_DOC_CONTEXT_CHARS
    for selected in selected_docs:
        if not isinstance(selected, dict) or not selected.get("id"):
            raise ValueError("A selected Google Doc has an invalid ID.")
        document_id = str(selected["id"])
        response = session.get(
            f"{DOCS_URL}/{quote(document_id, safe='')}",
            params={"includeTabsContent": "true"},
            timeout=30,
        )
        payload = _response_json(response, "Docs")
        title = str(payload.get("title") or selected.get("name") or "Selected shop document")
        content = extract_document_text(payload)[: min(4000, remaining)]
        if content:
            documents.append({"title": title[:200], "text": content})
            remaining -= len(content)
        if remaining <= 0:
            break
    return documents


def extract_document_text(document):
    pieces = []

    def visit(value):
        if isinstance(value, dict):
            text_run = value.get("textRun")
            if isinstance(text_run, dict) and isinstance(text_run.get("content"), str):
                pieces.append(text_run["content"])
            for key, child in value.items():
                if key != "textRun":
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    if isinstance(document, dict):
        visit(document.get("body", {}))
        visit(document.get("tabs", []))
    text = "".join(pieces)
    return text[:MAX_DOC_CONTEXT_CHARS].strip()


def append_booking_to_sheet(session, spreadsheet_id, booking):
    spreadsheet_id = str(spreadsheet_id or "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{5,256}", spreadsheet_id):
        raise ValueError("No valid shop-selected Google Sheet is configured.")
    range_name = quote("Bookings!A:F", safe="!:$")
    url = f"{SHEETS_URL}/{quote(spreadsheet_id, safe='')}/values/{range_name}:append"
    response = session.post(
        url,
        params={
            "valueInputOption": "RAW",
            "insertDataOption": "INSERT_ROWS",
            "includeValuesInResponse": "false",
        },
        json={
            "majorDimension": "ROWS",
            "values": [[
                str(booking.get("created_at") or ""),
                str(booking.get("booking_id") or ""),
                str(booking.get("customer_name") or "")[:120],
                str(booking.get("customer_email") or "")[:254],
                str(booking.get("amount_cents") or ""),
                str(booking.get("application_fee_cents") or ""),
            ]],
        },
        timeout=20,
    )
    payload = _response_json(response, "Sheets")
    return str(payload.get("updates", {}).get("updatedRange") or "row appended")


def send_booking_confirmation(session, booking, shop_name):
    email = str(booking.get("customer_email") or "").strip()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email) or "\r" in email or "\n" in email:
        raise ValueError("The booking does not have a valid confirmation email address.")
    amount = booking.get("amount_cents")
    if not isinstance(amount, int) or amount < 1:
        raise ValueError("The confirmed booking has an invalid deposit amount.")
    message = EmailMessage(policy=SMTP)
    message["To"] = email
    message["Subject"] = f"TatBot deposit confirmed - {str(shop_name or 'Tattoo shop')[:100]}"
    message.set_content(
        f"Your ${amount / 100:.2f} deposit for {str(shop_name or 'the tattoo shop')[:100]} is confirmed. "
        f"The shop will follow up about appointment timing. Booking reference: {booking['booking_id']}."
    )
    raw = base64.urlsafe_b64encode(message.as_bytes()).decode("ascii").rstrip("=")
    response = session.post(GMAIL_SEND_URL, json={"raw": raw}, timeout=20)
    payload = _response_json(response, "Gmail")
    message_id = str(payload.get("id") or "")
    if not message_id:
        raise ValueError("Gmail did not confirm the booking confirmation message.")
    return message_id


def find_selected_booking_contact(session, customer_email):
    customer_email = str(customer_email or "").strip()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", customer_email):
        raise ValueError("Select a booking with a valid customer email address.")
    response = session.get(
        PEOPLE_SEARCH_URL,
        params={
            "query": customer_email,
            "readMask": "names,emailAddresses,phoneNumbers",
            "pageSize": 30,
            "sources": "READ_SOURCE_TYPE_CONTACT",
        },
        timeout=20,
    )
    payload = _response_json(response, "Contacts")
    matches = []
    for result in payload.get("results", []):
        person = result.get("person", {}) if isinstance(result, dict) else {}
        emails = person.get("emailAddresses", []) if isinstance(person, dict) else []
        if any(
            isinstance(item, dict)
            and str(item.get("value") or "").casefold() == customer_email.casefold()
            for item in emails
        ):
            matches.append(person)
    if len(matches) > 1:
        raise ValueError("More than one Google Contact matches this booking email.")
    if not matches:
        return None
    person = matches[0]
    names = person.get("names", [])
    phones = person.get("phoneNumbers", [])
    return {
        "name": str(names[0].get("displayName") or "") if names and isinstance(names[0], dict) else "",
        "email": customer_email,
        "phone": str(phones[0].get("value") or "") if phones and isinstance(phones[0], dict) else "",
    }


def _parse_datetime(value):
    if isinstance(value, datetime):
        parsed = value
    else:
        raw = str(value or "").strip()
        if not raw or len(raw) > 64:
            raise ValueError("Enter an ISO 8601 date and time with a UTC offset.")
        try:
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError("Enter an ISO 8601 date and time with a UTC offset.") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("Enter an ISO 8601 date and time with a UTC offset.")
    return parsed


def _response_json(response, service, expected_statuses=(200,)):
    if response.status_code not in expected_statuses:
        raise GoogleIntegrationAPIError(service, response.status_code)
    try:
        payload = response.json()
    except (ValueError, TypeError) as error:
        raise ValueError(f"Google {service} returned an invalid JSON response.") from error
    if not isinstance(payload, dict):
        raise ValueError(f"Google {service} returned an invalid response.")
    return payload


def _is_matching_tatbot_event(existing, requested):
    properties = existing.get("extendedProperties", {}).get("private", {})
    if (
        existing.get("id") != requested["id"]
        or properties.get("tatbotBookingId")
        != requested["extendedProperties"]["private"]["tatbotBookingId"]
    ):
        return False
    for boundary in ("start", "end"):
        existing_time = existing.get(boundary, {}).get("dateTime")
        requested_time = requested[boundary]["dateTime"]
        if not existing_time or _parse_datetime(existing_time) != _parse_datetime(requested_time):
            return False
    return True
