---
title: TatBot
emoji: 🖤
colorFrom: gray
colorTo: red
sdk: gradio
sdk_version: 6.28.0
app_file: app.py
short_description: Cross-platform tattoo shop assistant
python_version: "3.12"
startup_duration_timeout: 15m
---

# TatBot

TatBot combines shop-approved FAQ answers, local Qwen replies for supported questions, a safe fallback for unknown questions, visitor feedback, and a reviewable suggestion queue. Each deployment is configured for one shop during protected first-run setup; this is not a shared multi-shop service. The web app remains available as a PWA, and `native/` adds double-click desktop installers plus native Android and iOS app projects. Install shells connect to the shop's hosted TatBot deployment; they do not bundle the model or run the shop backend on the device.

## Install the web app

Open the hosted app over HTTPS, then:

- **Android:** In Chrome, choose **Install app** or **Add to Home screen**.
- **iPhone/iPad:** In Safari, choose **Share → Add to Home Screen**.
- **Windows/Linux:** In Chrome or Edge, choose **Install** from the address bar or browser menu.

TatBot needs an internet connection to answer questions. If the connection drops, the installed app displays an offline notice; it does not cache conversations or shop data.

## Build desktop installers

Install Node.js 22.12+ and run `npm ci` from `native/`.

- **Windows:** `npm run build:windows` produces a one-click per-user `.exe` installer with a desktop shortcut in `native/release/`.
- **Linux:** Run `npm run build:linux` (or `./scripts/build-linux.sh`) on a Linux machine to produce an `.AppImage` and `.deb` in `native/release/`. Launch the AppImage directly; double-click the `.deb` in a graphical package installer to install it.

The desktop installer prompts the shop owner for its HTTPS TatBot deployment on first launch and remembers that address. The **Change app server…** menu option lets shops switch deployments.

## Build an Android APK

Install Node.js 22.12+, JDK 21, and Android Studio/SDK tools (including Android SDK Platform 36 and Build Tools 35.0.0). Set `JAVA_HOME`, `ANDROID_HOME` or `ANDROID_SDK_ROOT`, and `TATBOT_APP_URL` to this shop's HTTPS deployment, then run:

```powershell
cd native
npm ci
npm run build:android:apk
```

The directly installable debug APK is written to `native/android/app/build/outputs/apk/debug/app-debug.apk`. Android may ask the user to allow installation from the browser or file manager. This debug APK is for testing/sideloading; a Play Store release needs a separately signed release build and signing key. Each native mobile package is built for a specific shop deployment using `TATBOT_APP_URL`; do not share one deployment between unrelated shops.

## iOS distribution

Run `npm ci` and `TATBOT_APP_URL=https://your-shop-deployment.example npm run prepare:ios` on macOS, then open `native/ios/App/App.xcodeproj` in Xcode. Building and installing on iPhone requires macOS/Xcode, an Apple Developer signing team and provisioning profile; distributing to other people normally requires TestFlight or the App Store review process. This repository cannot provide a signing identity or promise one-click iOS installation.

## Run the server

Install dependencies with `python -m pip install -r requirements.txt`, then run `python app.py`. The server listens on port `7860` by default; set `PORT` to override it. The model runs on a supported Hugging Face ZeroGPU deployment; other environments automatically use the FAQ fallback when local generation is unavailable.

## First-run shop setup

Set `TATBOT_ADMIN_TOKEN` as a server secret before launching the app. In the **Shop setup** tab, the shop owner enters the public shop name, and optionally phone, email, scheduling-only link, website, address, hours, deposit details, and appearance. The token is checked server-side only; it is never persisted as shop profile data. Once a profile exists, further edits, FAQ learning, Stripe connection, payment-method selection, and booking records are protected in the **Learning** tab. Optional contact fields are omitted when left blank. Public Instagram/Facebook links are not part of initial setup; they stay locked until Google Business Profile validation succeeds.

Set `TATBOT_KB_FILE` to a persistent writable path (for example `/data/knowledge.json` on a deployment with a persistent `/data` volume) so the configured profile and FAQ edits survive server restarts. To start a new shop setup, provide a fresh per-shop data file; the app is intentionally single-shop per deployment.

## Google Business Profile validation

Before any public social links can be added, an administrator must authorize the Google account that manages the shop's Business Profile. TatBot uses Google's OAuth authorization-code flow and requests only the API-required `https://www.googleapis.com/auth/business.manage` scope. It then lists locations accessible to that authorized account and requires one unique location whose title and available configured address, phone, and website identifiers match the shop. Google sign-in alone never counts as validation. The app does not collect Google passwords or persist Google access tokens. If the shop identity details change after validation, the verification and saved social links are cleared.

Configure these values as server secrets; never paste credentials into chat or shop profile fields:

- `TATBOT_GOOGLE_CLIENT_ID`
- `TATBOT_GOOGLE_CLIENT_SECRET`
- `TATBOT_PUBLIC_URL` (the public HTTPS origin)

Create a Google OAuth **Web application** client and register `https://<your-tatbot-host>/google-business/oauth/callback` as an authorized redirect URI. Enable the Google Business Profile Business Information API and complete Google's API access approval and OAuth consent-screen requirements. Google currently requires eligible applicants to manage an active, verified Business Profile for 60+ days and have a website listed on that profile before requesting API access. A missing credential, API rejection (including HTTP 403), absent or ambiguous location match, or missing identity match leaves social links unavailable; do not bypass the gate. See [Google Business Profile API prerequisites](https://developers.google.com/my-business/content/prereqs), [location listing](https://developers.google.com/my-business/reference/businessinformation/rest/v1/accounts.locations/list), and [OAuth web-server flow](https://developers.google.com/identity/protocols/oauth2/web-server).

Staff can edit the full FAQ knowledge base, approve visitor suggestions, and explicitly publish updates to the Hugging Face dataset when `HF_TOKEN` is configured. Chat messages and feedback are written to `chat_log.jsonl`; low-match questions and negative feedback are stored in `suggestions.json`. Booking requests and payment states are stored in `bookings.sqlite3`. Storage uses `TATBOT_LOG_DIR` when configured, otherwise `/data/logs` when writable, then the app's local `logs` folder. Use a persistent writable volume for shop settings, logs, and booking records. Visitors are informed that messages may be logged; they should not share sensitive personal information.

## Google Calendar and selected shop files

Google Business Profile validation above is a mandatory gate: the account must manage a uniquely matching shop location before the protected **Learning → Google Calendar, Drive, Gmail, and Contacts** controls can connect services. The separate OAuth authorization-code flow requests only these service scopes:

- Calendar free/busy and events on the primary calendar. TatBot checks busy intervals and creates private appointment events only; it does not read other event details or modify/delete existing events. An appointment can be scheduled only for a deposit-confirmed booking.
- `drive.file` for files explicitly selected through Google Picker. TatBot reads selected Docs as untrusted FAQ reference context and appends paid booking rows only to the selected Sheet's `Bookings!A:F` range (booking time, ID, customer name/email, deposit amount, and platform fee). Google technically allows modification of selected files under this scope; TatBot's code does not edit Docs or update/delete Sheet rows.
- `gmail.send` for deposit-confirmation messages only; TatBot does not read the inbox.
- `contacts.readonly` to search the exact email for one admin-selected booking. Google's scope can permit broad contact reading; TatBot does not enumerate contacts and does not store lookup results.

The shop owner enables Gmail and Sheets automation separately in the protected settings. These actions run only after a Stripe test-mode webhook verifies the deposit; uncertain sends/appends are not automatically repeated. Calendar availability and event scheduling, loading selected Docs, and looking up an individual booking contact are explicit admin actions. Selected Docs are held in server memory for the current process only and are discarded on restart or disconnect. OAuth credentials and selected file IDs are encrypted in `google-integrations.enc` under `TATBOT_LOG_DIR` (or the app's selected log directory); keep that file and the encryption key on persistent, protected storage.

Set these additional server secrets:

- `TATBOT_GOOGLE_TOKEN_ENCRYPTION_KEY`: a Fernet key kept only in the server secret manager. Generate one with `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`. Rotating it makes the existing encrypted integration file unreadable; disconnect/reconnect first or remove that file during a planned rotation.
- `TATBOT_GOOGLE_API_KEY`: a Google API key for Picker, restricted to this deployment's HTTPS referrer and the required Picker API.
- `TATBOT_GOOGLE_PROJECT_NUMBER`: the Google Cloud project number used by Picker.

Register `https://<your-tatbot-host>/google-integrations/oauth/callback` as an authorized redirect URI on the same Google OAuth Web application client used for Business Profile validation. Enable the Google Calendar, Drive, Docs, Sheets, Gmail, People, and Picker APIs for the project. Google OAuth consent-screen configuration, verification, or API approval may be required for these scopes; the app fails closed when credentials, granted scopes, API access, or selected-file permission are missing. Review Google's consent screen carefully before authorizing. No live Google account or booking actions are configured by this repository.

## Fee model and payment boundary

TatBot itself is free to use; there is no app-access charge. The platform fee is 13% of each deposit, deducted before the shop receives its share; it replaces the earlier $5-on-$60 and $10-on-$100 examples. Direct Stripe Connect charges collect that application fee, while Stripe processing costs are charged to the connected shop. The customer is not charged a processing surcharge.

The **Book** tab creates a deposit checkout and a pending booking request. TatBot marks it paid only after a signed Stripe Connect webhook confirms the completed Checkout Session and PaymentIntent, exact deposit amount, connected account, and 13% application fee. Returning from Checkout alone never confirms a booking. When enabled, deposit-confirmation email and selected-Sheet append actions run only after this verification; the shop owner schedules appointment timing through the protected Calendar controls. No off-app payment or manual transfer path is offered.

This repository is restricted to Stripe **test mode** and does not permit live API keys or live webhook events. Configure these values in the server's secret manager (for example, Hugging Face Space Settings), never in chat or shop profile fields:

- `TATBOT_PUBLIC_URL`: this shop's public HTTPS TatBot origin.
- `TATBOT_STRIPE_SECRET_KEY`: a Stripe test secret key (`sk_test_...`).
- `TATBOT_STRIPE_CLIENT_ID`: the test Connect OAuth client ID.
- `TATBOT_STRIPE_WEBHOOK_SECRET`: the test webhook signing secret (`whsec_...`).

Register `https://<your-tatbot-host>/stripe/webhook` in Stripe test mode for connected-account events `checkout.session.completed`, `checkout.session.async_payment_succeeded`, and `checkout.session.async_payment_failed`. The shop owner connects its Stripe account through the protected **Learning → Payments and booking** OAuth flow; TatBot stores only the connected account ID, not OAuth tokens or provider secrets. The owner selects enabled methods there. Stripe Checkout methods currently offered are cards, Cash App Pay (US eligibility), Stripe-processed PayPal (eligible business locations), and Stripe stablecoin (where Stripe enables it). Method availability also depends on Stripe account approval and Dashboard activation. Venmo is not a separate supported method in this integration; person-to-person links, payment URLs, and manual deposit instructions are blocked from TatBot's public setup/FAQ answers. Use Stripe's test cards and test webhooks only; no live charge is made.

The app loads its initial FAQ data from `knowledge.json`, falling back to the public Hugging Face dataset if needed. Its PWA manifest, icon, service worker, and offline notice are served by the same app.
