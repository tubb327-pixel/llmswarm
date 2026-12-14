"""Read-only Google Business Profile access checks for shop onboarding."""
import hashlib
import json
import re
import unicodedata
from urllib.parse import urlparse


GOOGLE_BUSINESS_SCOPE = "https://www.googleapis.com/auth/business.manage"
LOCATIONS_ENDPOINT = "https://mybusinessbusinessinformation.googleapis.com/v1/accounts/-/locations"
LOCATION_READ_MASK = "name,title,storefrontAddress,websiteUri,phoneNumbers"
SOCIAL_MEDIA_HOSTS = (
    "beacons.ai",
    "bluesky.com",
    "bsky.app",
    "facebook.com",
    "fb.com",
    "instagram.com",
    "linktr.ee",
    "linkedin.com",
    "mastodon.social",
    "medium.com",
    "pinterest.com",
    "reddit.com",
    "snapchat.com",
    "threads.net",
    "tiktok.com",
    "twitch.tv",
    "telegram.me",
    "telegram.org",
    "t.me",
    "twitter.com",
    "x.com",
    "wa.me",
    "whatsapp.com",
    "youtu.be",
    "youtube.com",
)


class GoogleBusinessAPIError(Exception):
    def __init__(self, status_code):
        self.status_code = status_code
        super().__init__(f"Google Business Profile API returned HTTP {status_code}.")


class BusinessProfileNotFound(Exception):
    pass


class BusinessProfileAmbiguous(Exception):
    pass


def is_verified(shop):
    if not isinstance(shop, dict) or shop.get("google_business_verified") is not True:
        return False
    resource_name = str(shop.get("google_business_location_name") or "")
    title = str(shop.get("google_business_profile_title") or "").strip()
    verified_at = str(shop.get("google_business_verified_at") or "")
    if not resource_name.startswith("locations/") or not title or not verified_at:
        return False
    return bool(
        shop.get("name")
        and _normalize(shop["name"]) == _normalize(title)
        and shop.get("google_business_identity_hash") == identity_fingerprint(shop)
    )


def identity_fingerprint(shop):
    identity = {
        key: _normalize(shop.get(key))
        for key in ("name", "address", "phone_raw", "phone", "website_url")
    }
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def without_verification_metadata(shop):
    return {
        key: value
        for key, value in shop.items()
        if not key.startswith("google_business_")
    }


def create_oauth_flow(client_id, client_secret, redirect_uri, state=None):
    parsed = urlparse(str(redirect_uri or ""))
    if (
        not client_id
        or not client_secret
        or parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
    ):
        raise ValueError("Google OAuth requires server credentials and a public HTTPS callback URL.")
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
        scopes=[GOOGLE_BUSINESS_SCOPE],
        state=state,
        redirect_uri=redirect_uri,
    )


def has_social_media_link(value):
    for match in re.finditer(r"\b(?:https?://|www\.)[^\s)>\]]+", str(value or ""), re.IGNORECASE):
        candidate = match.group(0)
        if candidate.casefold().startswith("www."):
            candidate = "https://" + candidate
        try:
            host = (urlparse(candidate).hostname or "").casefold().rstrip(".")
        except ValueError:
            continue
        if _is_social_host(host):
            return True
    return False


def is_social_media_url(value):
    candidate = str(value or "").strip()
    if candidate.casefold().startswith("www."):
        candidate = "https://" + candidate
    try:
        host = (urlparse(candidate).hostname or "").casefold().rstrip(".")
    except ValueError:
        return False
    return _is_social_host(host)


def _is_social_host(host):
    return any(host == domain or host.endswith("." + domain) for domain in SOCIAL_MEDIA_HOSTS)


def remove_social_media_links(value):
    pattern = r"\b(?:https?://|www\.)[^\s)>\]]+"
    return re.sub(
        pattern,
        lambda match: (
            "[social link withheld until Google Business Profile verification]"
            if has_social_media_link(match.group(0))
            else match.group(0)
        ),
        str(value or ""),
        flags=re.IGNORECASE,
    )


def list_accessible_locations(session):
    params = {"readMask": LOCATION_READ_MASK, "pageSize": 100}
    locations = []
    seen_pages = set()
    while True:
        response = session.get(LOCATIONS_ENDPOINT, params=params, timeout=20)
        if response.status_code != 200:
            raise GoogleBusinessAPIError(response.status_code)
        payload = response.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("locations", []), list):
            raise ValueError("Google returned an invalid Business Profile location list.")
        locations.extend(payload.get("locations", []))
        page_token = payload.get("nextPageToken")
        if not page_token:
            return locations
        if not isinstance(page_token, str) or page_token in seen_pages:
            raise ValueError("Google returned an invalid Business Profile page token.")
        seen_pages.add(page_token)
        params["pageToken"] = page_token


def find_matching_location(locations, shop):
    matches = []
    seen = set()
    for location in locations:
        if not isinstance(location, dict):
            continue
        resource_name = str(location.get("name") or "")
        if not resource_name.startswith("locations/") or resource_name in seen:
            continue
        seen.add(resource_name)
        basis = _matching_identity_fields(location, shop)
        if basis:
            matches.append((location, basis))
    if not matches:
        raise BusinessProfileNotFound
    if len(matches) != 1:
        raise BusinessProfileAmbiguous
    return matches[0]


def _matching_identity_fields(location, shop):
    if _normalize(shop.get("name")) != _normalize(location.get("title")):
        return []
    checks = []
    shop_address = str(shop.get("address") or "").strip()
    profile_address = location.get("storefrontAddress")
    if shop_address and isinstance(profile_address, dict):
        address_text = " ".join(
            [
                *(
                    profile_address.get("addressLines", [])
                    if isinstance(profile_address.get("addressLines"), list)
                    else []
                ),
                str(profile_address.get("locality") or ""),
                str(profile_address.get("administrativeArea") or ""),
                str(profile_address.get("postalCode") or ""),
                str(profile_address.get("regionCode") or ""),
            ]
        )
        if address_text.strip():
            checks.append(("address", _address_matches(shop_address, profile_address)))

    shop_phone = str(shop.get("phone_raw") or shop.get("phone") or "")
    profile_phones = location.get("phoneNumbers")
    if shop_phone and isinstance(profile_phones, dict):
        listed_phones = [profile_phones.get("primaryPhone", "")]
        additional = profile_phones.get("additionalPhones", [])
        if isinstance(additional, list):
            listed_phones.extend(
                item.get("number", "") for item in additional if isinstance(item, dict)
            )
        listed_phones = [str(phone) for phone in listed_phones if phone]
        if listed_phones:
            checks.append(("phone", any(_phone_matches(shop_phone, phone) for phone in listed_phones)))

    shop_website = _website_host(shop.get("website_url"))
    profile_website = _website_host(location.get("websiteUri"))
    if shop_website and profile_website:
        checks.append(("website", shop_website == profile_website))

    if not checks or not all(matches for _, matches in checks):
        return []
    return [field for field, _ in checks]


def _address_matches(shop_address, profile_address):
    aliases = {
        "avenue": "ave",
        "boulevard": "blvd",
        "drive": "dr",
        "highway": "hwy",
        "lane": "ln",
        "parkway": "pkwy",
        "road": "rd",
        "street": "st",
        "suite": "ste",
    }

    def tokens(value):
        value = unicodedata.normalize("NFKC", str(value or "")).casefold()
        value = re.split(r"(?:\b(?:apt|apartment|suite|ste|unit)\b|#)", value, maxsplit=1)[0]
        return {
            aliases.get(token, token)
            for token in re.findall(r"[\w]+", value)
            if token not in {"the", "of", "and"}
        }

    street_lines = profile_address.get("addressLines", [])
    if not isinstance(street_lines, list):
        return False
    profile_street = tokens(street_lines[0] if street_lines else "")
    profile_area = tokens(" ".join(
        str(profile_address.get(field) or "")
        for field in ("locality", "administrativeArea", "postalCode", "regionCode")
    ))
    shop_parts = [part.strip() for part in str(shop_address).split(",") if part.strip()]
    shop_street = tokens(shop_parts[0] if shop_parts else shop_address)
    shop_area = tokens(" ".join(shop_parts[1:]))
    return bool(shop_street) and shop_street == profile_street and (
        not shop_area or shop_area.issubset(profile_area)
    )


def _phone_matches(shop_phone, profile_phone):
    shop_digits = re.sub(r"\D", "", shop_phone)
    profile_digits = re.sub(r"\D", "", profile_phone)
    if len(shop_digits) < 7 or len(profile_digits) < 7:
        return False
    if shop_digits == profile_digits:
        return True
    return (
        len(shop_digits) >= 10
        and len(profile_digits) >= 10
        and shop_digits[-10:] == profile_digits[-10:]
    )


def _website_host(value):
    if is_social_media_url(value):
        return ""
    try:
        parsed = urlparse(str(value or "").strip())
    except ValueError:
        return ""
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        return ""
    host = parsed.hostname.casefold().rstrip(".")
    return host[4:] if host.startswith("www.") else host


def _normalize(value):
    normalized = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return " ".join(re.findall(r"[\w]+", normalized))
