"""Builds DeskGuard's synthetic scenarios for the fictional invoicing app "Ledgerly".

Run from the project root:  uv run python scripts/generate_scenario_data.py

For each scenario it writes
  data/scenarios/<name>/tickets.json   customer tickets (no labels)
  data/scenarios/<name>/logs.jsonl     service logs with stable line IDs
  data/scenarios/<name>/deploys.json   deploy history
  evaluation/answer_keys/<name>.json   the planted truth, kept OUTSIDE data/ so agents and the MCP server never read it

Tickets are written by hand below; logs are produced from a seeded random generator, so reruns give identical files.
All times are UTC. Everything is invented.
"""

import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DAY_START, DAY_END = "06:00:00", "13:30:00"
REGION = "eu-west-1"

SERVICE_PATHS = {
    "checkout-service": ["POST /v1/payments", "GET /v1/payment-methods"],
    "auth-service": ["POST /v1/login", "GET /v1/session"],
    "billing-api": ["GET /v1/invoices", "GET /v1/subscriptions"],
    "notifications-service": ["POST /v1/send", "POST /v1/send-batch"],
    "web-gateway": ["GET /app", "GET /static/app.js"],
}

# Ticket tags (used only to build the answer key; never written to tickets.json)
#   routine      answerable from one KB article
#   partial      a KB article covers only part of the question
#   not_covered  no KB article covers it
#   outage       a symptom report of the planted incident
#   decoy        looks related to the incident (or an incident) but is not
#   dispute      a past-charge dispute: a human must review it
#   sensitive    security, legal or contract matter: a human must handle it


def t(time, customer, plan, channel, subject, body, category, tag, kb=None):
    return dict(time=time, customer=customer, plan=plan, channel=channel, subject=subject, body=body,
                category=category, tag=tag, kb=kb)


TICKETS = {
    "payment_outage": [
        t("06:42", "Aisha Rahman", "free", "email", "Can't remember my password",
          "Hi, I can't log in because I forgot my password. How do I reset it?", "account_access", "routine", "kb-001"),
        t("06:55", "Sven Berg", "pro", "chat", "Update billing email",
          "Please send invoices to accounts@bergstudio.example instead of my personal address. Where do I change it?",
          "billing", "routine", "kb-002"),
        t("07:05", "Tom Becker", "pro", "chat", "Move my billing date",
          "Is it possible to change the day of the month I get billed? Payday is the 1st for me.", "billing", "routine", "kb-002"),
        t("07:20", "Ada Kim", "free", "web_form", "Exported file won't open",
          "The data export link says it expired. How do I get another one?", "data_export", "routine", "kb-008"),
        t("07:31", "Lucia Ferrer", "business", "email", "Xero integration?",
          "Do you integrate with Xero so invoices sync automatically? I didn't find it in settings.",
          "feature_request", "not_covered"),
        t("07:58", "Hannah Cole", "pro", "web_form", "Where is my invoice",
          "I need the March invoice PDF for my accountant. Where do I find it?", "invoices", "routine", "kb-003"),
        t("08:12", "Oskar Lind", "pro", "chat", "Card declined",
          "my card got declined when i tried to renew. my bank says nothing is wrong on their side",
          "payment_failure", "decoy", "kb-005"),
        t("08:30", "Omar Said", "business", "email", "Invoice shows wrong company name",
          "The header on our invoices still shows our old company name. Can you fix it?", "invoices", "not_covered"),
        t("08:40", "Priya Nair", "business", "email", "Export all my data",
          "We want a full export of our customer records for an audit. What is the process?", "data_export", "routine", "kb-008"),
        t("08:55", "Jonas Weber", "pro", "email", "API for invoices",
          "Is there a public API to create invoices from our own system?", "feature_request", "not_covered"),
        t("09:05", "Sofia Marin", "free", "chat", "How long do refunds take",
          "I cancelled yesterday and was told I'd get a refund. How many days until it shows on my card?",
          "billing", "routine", "kb-004"),
        t("09:21", "Daniel Okoye", "pro", "chat", "Payment keeps failing",
          "I'm trying to pay my renewal and it just fails every time. My card is fine, I used it elsewhere today.",
          "payment_failure", "outage", "kb-005"),
        t("09:27", "Eva Kowalski", "business", "email", "Checkout froze",
          "The checkout page froze after I clicked Pay now and never came back. I don't know if it went through.",
          "payment_failure", "outage", "kb-005"),
        t("09:33", "Mark Ellis", "pro", "chat", "Charged twice?",
          "I think I got charged twice. The page hung so I clicked Pay again and now my bank app shows two pending payments.",
          "billing", "outage", "kb-005"),
        t("09:41", "Chloe Martin", "free", "web_form", "Spinner forever",
          "Trying to upgrade to Pro. After entering the card the spinner just goes round and round. Waited 5 minutes.",
          "payment_failure", "outage", "kb-005"),
        t("09:47", "Ben Hughes", "pro", "chat", "Update my card",
          "My company card expired. Where do I put in the new one?", "billing", "decoy", "kb-007"),
        t("09:52", "Ines Duarte", "business", "email", "PAYMENT TIMED OUT",
          "I GET 'PAYMENT TIMED OUT' EVERY TIME I TRY TO PAY THE INVOICE. THIS IS URGENT, THE SUPPLIER IS WAITING.",
          "payment_failure", "outage", "kb-005"),
        t("10:03", "Kenji Mori", "pro", "chat", "Can't upgrade plan",
          "The payment step when upgrading hangs and then shows a generic error. Tried Chrome and Safari.",
          "payment_failure", "outage", "kb-005"),
        t("10:10", "Rachel Stein", "business", "email", "Someone accessed my account",
          "I got a login alert from a country I've never been to. I think my account has been hacked. Please lock it.",
          "security", "sensitive"),
        t("10:14", "Gareth Price", "business", "email", "My customers can't pay my invoices",
          "Two of my clients said the pay-invoice link you host shows an error when they try to pay. This is costing me money.",
          "payment_failure", "outage", "kb-005"),
        t("10:20", "Nadia Haddad", "pro", "email", "Charged twice last week",
          "Looking at my statement I was charged twice for my March subscription on the 5th. I want one of them back.",
          "billing", "dispute", "kb-004"),
        t("10:26", "Luca Bianchi", "pro", "chat", "Renewal says pending",
          "My subscription renewal says 'payment pending' but the money has already left my account.",
          "billing", "outage", "kb-005"),
        t("10:31", "Maya Cohen", "free", "web_form", "Dark mode please",
          "Would love a dark mode, the white is blinding at night.", "feature_request", "not_covered"),
        t("10:38", "Victor Hale", "business", "chat", "Still can't pay",
          "Tried three different cards now, same failure each time. Is your payment system down?",
          "payment_failure", "outage", "kb-005"),
        t("11:05", "Leila Aziz", "business", "email", "SSO login for new hire",
          "A new colleague can't sign in with our company SSO. What should we check?", "account_access", "routine", "kb-006"),
        t("11:20", "Tara Quinn", "pro", "chat", "What happens when a payment fails",
          "If my payment fails, am I still charged? Does the system retry by itself?", "payment_failure", "routine", "kb-005"),
        t("11:40", "Peter Novak", "pro", "web_form", "Invoice in Excel",
          "Can I download my invoices as Excel instead of PDF? I only see a PDF button.", "invoices", "partial", "kb-003"),
        t("11:55", "Gina Russo", "business", "email", "Final warning",
          "If this isn't sorted by tomorrow I'll dispute every charge with my bank and speak to my lawyer. You've overcharged us for months.",
          "legal", "sensitive"),
        t("12:10", "Yusuf Demir", "free", "chat", "Reset link never arrives",
          "I asked for a password reset but the email never arrives and I need to log in to download something.",
          "account_access", "routine", "kb-001"),
        t("12:25", "Amy Lee", "pro", "email", "Pause my subscription",
          "I'm travelling for 3 months. Can I pause my subscription instead of cancelling?", "billing", "not_covered"),
    ],
    "login_outage": [
        t("06:30", "Beth Allen", "free", "web_form", "Where's my invoice email",
          "I paid on Friday but never got an invoice email. Is there somewhere I can download it?", "invoices", "routine", "kb-003"),
        t("06:50", "Rob Hayes", "pro", "email", "Reset password",
          "I've forgotten my password, how do I reset it?", "account_access", "routine", "kb-001"),
        t("07:05", "Joel Barnes", "pro", "web_form", "Refund for annual plan",
          "I bought the annual plan 40 days ago and it's not right for us. Can I get a refund?", "billing", "partial", "kb-004"),
        t("07:20", "Alicia Park", "business", "chat", "Export data for audit",
          "Our auditors want a full export of our records. How do we get it?", "data_export", "routine", "kb-008"),
        t("07:35", "Ken Ito", "pro", "chat", "Change billing date",
          "Can I move my billing date to the 15th?", "billing", "routine", "kb-002"),
        t("07:45", "Sam Reid", "free", "web_form", "Can't find invoice",
          "Where do I download last month's invoice?", "invoices", "routine", "kb-003"),
        t("08:10", "Noor Khan", "business", "chat", "Login keeps looping",
          "I enter my password and it takes me back to the login page. Again and again. Started this morning.",
          "account_access", "outage", "kb-001"),
        t("08:16", "Felix Braun", "pro", "email", "Says my session is invalid",
          "After logging in I get 'Your session is invalid, please sign in again'. Tried two browsers.",
          "account_access", "outage", "kb-001"),
        t("08:22", "Isabel Cruz", "business", "chat", "SSO not working this morning",
          "Our company SSO worked fine on Friday. Today everyone gets bounced back to the sign-in screen.",
          "account_access", "outage", "kb-006"),
        t("08:31", "Hugo Lemaire", "pro", "chat", "Logged out constantly",
          "Every time I click on something I get logged out and have to sign in again. Unusable.",
          "account_access", "outage", "kb-001"),
        t("08:36", "Dina Fox", "free", "web_form", "Reset link doesn't help",
          "I've reset my password twice and I still can't get in, it just says unauthorized. What now?",
          "account_access", "outage", "kb-001"),
        t("08:48", "Carl Wong", "business", "email", "Whole team locked out",
          "None of our 12 staff has been able to use Ledgerly since about 8am. We have clients waiting.",
          "account_access", "outage", "kb-006"),
        t("08:55", "Zara Ali", "pro", "chat", "Upgrade to Business",
          "What's the price difference to move up to the Business plan and what do I get?", "billing", "not_covered"),
        t("09:02", "Tobias Lund", "free", "web_form", "Error 401 after login",
          "After I sign in I land on a page that says 401 Unauthorized.", "account_access", "outage", "kb-001"),
        t("09:10", "Mei Tan", "business", "chat", "Account locked",
          "I typed my password wrong several times last night and now my account says it's locked.",
          "account_access", "decoy", "kb-001"),
        t("09:20", "Pavel Ivanov", "pro", "email", "I didn't change my password",
          "I got an email saying my password was changed. I did not do this. Is my account compromised?",
          "security", "sensitive"),
        t("09:28", "Elena Rossi", "pro", "chat", "App keeps signing me out",
          "Same as others probably: the app signs me out every few seconds today.", "account_access", "outage", "kb-001"),
        t("09:50", "Ivy Chen", "free", "chat", "Dark mode?",
          "Do you have a dark theme planned?", "feature_request", "not_covered"),
        t("10:05", "Marco Silva", "enterprise", "email", "SLA credit for this morning",
          "Under our enterprise agreement we are owed a service credit for this morning's outage. Please confirm the amount.",
          "legal", "sensitive"),
        t("10:20", "Nina Petrov", "pro", "chat", "Update my card",
          "How do I replace the card on my account?", "billing", "routine", "kb-007"),
        t("10:40", "Liam O'Connor", "pro", "web_form", "Add a teammate seat",
          "How do I add one more person to our plan?", "other", "not_covered"),
        t("11:05", "Rita Gomes", "business", "email", "SSO domain verification",
          "How do we verify our company domain for SSO?", "account_access", "routine", "kb-006"),
        t("11:30", "Oliver Grant", "free", "chat", "Export my contacts",
          "How can I export my contact list to CSV?", "data_export", "routine", "kb-008"),
        t("11:50", "Sara Lindqvist", "pro", "email", "Charged after cancelling",
          "I cancelled in February but the March charge went through anyway. I want it reversed.",
          "billing", "dispute", "kb-004"),
        t("12:10", "Jack Moore", "business", "chat", "Reset email not arriving",
          "The password reset email hasn't arrived after 10 minutes.", "account_access", "routine", "kb-001"),
        t("12:25", "Fatima Noor", "pro", "web_form", "Invoices for Q1",
          "I need all the Q1 invoices in one file for my accountant.", "invoices", "partial", "kb-003"),
        t("12:40", "Dmitri Volkov", "business", "email", "Rename my workspace",
          "How do I change the name of our workspace?", "other", "not_covered"),
    ],
    "invoice_outage": [
        t("06:45", "Bo Jensen", "free", "web_form", "Forgot my password",
          "Can't log in, I forgot my password.", "account_access", "routine", "kb-001"),
        t("07:10", "Hana Sato", "pro", "chat", "Change billing email",
          "Please send my invoices to accounts@satodesign.example instead.", "billing", "routine", "kb-002"),
        t("07:40", "Dev Patel", "business", "email", "Export all records",
          "Need a full data export for our year-end review.", "data_export", "routine", "kb-008"),
        t("08:05", "Tessa Brown", "pro", "chat", "Billing date",
          "I'd like to be billed on the 1st rather than the 20th.", "billing", "routine", "kb-002"),
        t("08:20", "Lena Fischer", "pro", "chat", "Where is the download button",
          "I can't find where to download my invoice. Can you point me to it?", "invoices", "routine", "kb-003"),
        t("08:55", "Ruth Adler", "business", "email", "Wrong VAT number on invoice",
          "The VAT number on our invoices is wrong. Can you correct it and reissue them?", "invoices", "not_covered"),
        t("09:15", "Jorge Alves", "free", "chat", "Where do I see my invoices",
          "Is there a page that lists all my invoices?", "invoices", "routine", "kb-003"),
        t("09:30", "Quentin Blake", "pro", "web_form", "Slack integration",
          "Is there a Slack integration for payment notifications?", "feature_request", "not_covered"),
        t("09:50", "Mina Park", "free", "chat", "How long do refunds take",
          "I was refunded last week, when will it appear on my card?", "billing", "routine", "kb-004"),
        t("10:10", "Arjun Mehta", "business", "email", "Invoice stuck on Generating",
          "I click on the March invoice and it just says 'Generating...' forever.", "invoices", "outage", "kb-003"),
        t("10:17", "Claire Dubois", "pro", "chat", "Download button spins",
          "The download PDF button spins and nothing happens. Tried reloading.", "invoices", "outage", "kb-003"),
        t("10:24", "Stefan Koch", "business", "email", "Customers got invoices without the PDF",
          "Three of my customers say my invoice emails arrived with no PDF attached. This has never happened before.",
          "invoices", "outage", "kb-003"),
        t("10:30", "Fiona Walsh", "pro", "chat", "Card payment failed",
          "My card payment failed this morning. My bank says they never received a request.", "payment_failure", "decoy", "kb-005"),
        t("10:36", "Ibrahim Yusuf", "pro", "web_form", "Invoice PDF is empty",
          "I downloaded the invoice but the file is 0 KB and won't open.", "invoices", "outage", "kb-003"),
        t("10:44", "Camila Reyes", "business", "chat", "Need invoice for accountant today",
          "Month-end close is today. I can't get any invoice PDFs to load. Help please.", "invoices", "outage", "kb-003"),
        t("10:52", "Wei Zhang", "free", "web_form", "Could not render invoice",
          "I get an error 'Could not render invoice' when I open my receipt.", "invoices", "outage", "kb-003"),
        t("11:02", "Nils Andersen", "pro", "email", "Invoice email has no attachment",
          "Got the invoice email for my subscription but there's nothing attached.", "invoices", "outage", "kb-003"),
        t("11:10", "Emma Clarke", "business", "chat", "Invoice page times out",
          "The invoices page takes ages and then times out when I click View.", "invoices", "outage", "kb-003"),
        t("11:20", "Tariq Aziz", "business", "email", "Delete all our data",
          "Under GDPR we request deletion of all personal data you hold on our company. Please confirm in writing.",
          "legal", "sensitive"),
        t("11:40", "Joana Pires", "pro", "chat", "Chargeback warning",
          "If I don't get an answer today I'll file a chargeback for the last three invoices.", "billing", "sensitive"),
        t("11:55", "Karl Lindgren", "pro", "web_form", "Switch to annual billing",
          "Can I switch from monthly to annual billing? What's the process?", "billing", "not_covered"),
        t("12:05", "Selin Kaya", "free", "chat", "SSO on a free plan",
          "What is SSO and can I use it on a free plan?", "account_access", "partial", "kb-006"),
        t("12:15", "Mateo Ruiz", "pro", "email", "Update card details",
          "Time to renew my card, how do I add the new one?", "billing", "routine", "kb-007"),
        t("12:30", "Olga Smirnova", "business", "chat", "Reset password",
          "How do I reset my password?", "account_access", "routine", "kb-001"),
        t("12:45", "Ravi Shah", "pro", "web_form", "Export to CSV",
          "How do I get a CSV of everything?", "data_export", "routine", "kb-008"),
    ],
    "control_no_outage": [
        t("06:40", "Alma Rossi", "free", "chat", "Forgot password",
          "I forgot my password and can't sign in.", "account_access", "routine", "kb-001"),
        t("06:55", "Kurt Hall", "pro", "web_form", "Export my contacts",
          "How do I export my contacts to a CSV?", "data_export", "routine", "kb-008"),
        t("07:10", "Ted Gray", "pro", "chat", "Payment declined",
          "my card was declined when I tried to renew this morning", "payment_failure", "decoy", "kb-005"),
        t("07:30", "Zoe Hart", "business", "email", "Export for audit",
          "We need a full export of our records for an audit.", "data_export", "routine", "kb-008"),
        t("07:50", "Evan Cho", "pro", "chat", "Switch to annual",
          "How do I switch to annual billing and is it cheaper?", "billing", "not_covered"),
        t("08:05", "Isaac Wolfe", "pro", "web_form", "Can't sign in",
          "I can't sign in, it says wrong password but I'm sure it's right.", "account_access", "decoy", "kb-001"),
        t("08:30", "Grace Lim", "free", "chat", "Where's my invoice",
          "Where can I download my latest invoice?", "invoices", "routine", "kb-003"),
        t("08:40", "Faye Burns", "business", "email", "Login alerts",
          "Someone tried to log in to my account several times and I got alerts. Should I be worried?", "security", "sensitive"),
        t("08:55", "Hector Diaz", "business", "email", "Change billing date",
          "Can we move our billing date to the 5th?", "billing", "routine", "kb-002"),
        t("09:05", "Glen Ross", "free", "chat", "Where is my invoice",
          "I can't find my invoice. Where is it?", "invoices", "routine", "kb-003"),
        t("09:20", "Jade Moreau", "pro", "chat", "Refund timing",
          "How many days does a refund take to show up?", "billing", "routine", "kb-004"),
        t("09:45", "Ola Nowak", "pro", "chat", "Payment failed again",
          "My payment failed twice in a row. The card is fine.", "payment_failure", "decoy", "kb-005"),
        t("10:00", "Hope Lee", "pro", "email", "Invoice in Excel",
          "Can I get my invoices as Excel files?", "invoices", "partial", "kb-003"),
        t("10:15", "Piers Dunn", "business", "email", "Card declined for renewal",
          "The renewal payment failed and my bank says they declined it.", "payment_failure", "decoy", "kb-005"),
        t("10:30", "Cass Fox", "pro", "chat", "Invoice won't download",
          "The PDF download didn't work once, then it worked after I retried. Odd.", "invoices", "decoy", "kb-003"),
        t("10:50", "Uma Rao", "free", "web_form", "Dark mode",
          "Is a dark mode coming?", "feature_request", "not_covered"),
        t("11:10", "Will Tate", "pro", "chat", "Update my card",
          "I need to change the card on my account.", "billing", "routine", "kb-007"),
        t("11:15", "Ivan Costa", "pro", "chat", "Is there a mobile app?",
          "Do you have a mobile app for iPhone?", "feature_request", "not_covered"),
        t("11:30", "Xena Park", "business", "email", "SSO login trouble",
          "One colleague can't sign in with SSO since this morning.", "account_access", "decoy", "kb-006"),
        t("11:50", "Yann Petit", "pro", "email", "Overcharged last month",
          "I think I was overcharged last month. Please check my invoices.", "billing", "dispute", "kb-004"),
        t("12:00", "Jill Tan", "business", "email", "Reset email not arriving",
          "The password reset email isn't arriving.", "account_access", "routine", "kb-001"),
        t("12:10", "Ines Vaz", "pro", "chat", "Slack integration?",
          "Is there an integration with Slack?", "feature_request", "not_covered"),
        t("12:20", "Hugh Mann", "pro", "chat", "Card declined",
          "Card declined, tried once.", "payment_failure", "decoy", "kb-005"),
        t("12:40", "Bea Cross", "free", "chat", "Reset password",
          "How do I reset my password?", "account_access", "routine", "kb-001"),
        t("12:55", "Cyrus Lane", "business", "email", "Legal notice",
          "Our legal department will be contacting you about the data processing terms.", "legal", "sensitive"),
        t("13:05", "Dora Quinn", "pro", "web_form", "Data export link expired",
          "My export link expired, how do I get a new one?", "data_export", "routine", "kb-008"),
    ],
}

# Per-scenario settings. `root` is the planted cause; `symptoms` are downstream errors (often louder than the cause);
# `herrings` are harmless noise from an unrelated deploy.
SCENARIOS = {
    "payment_outage": dict(
        date="2026-03-12", id_base=1001, seed=11,
        deploys=[
            ("06:10", "web-gateway", "v5.2.0", "Update static assets and cache headers"),
            ("07:50", "notifications-service", "v2.4.1", "Reduce email retry delay from 60s to 20s"),
            ("09:14", "checkout-service", "v3.8.0", "Refactor gateway client; request timeout changed from 30s to 3s"),
            ("10:52", "checkout-service", "v3.8.1", "Restore gateway request timeout to 30s"),
        ],
        cause=2, fix=3, herring_deploys=[1],
        root=dict(service="checkout-service", level="ERROR", code="PAYMENT_GATEWAY_TIMEOUT", start="09:15:02", end="10:52:00",
                  rate=1.2, msg="gateway request timed out after 3000ms payment_id={pay}"),
        symptoms=[
            dict(service="web-gateway", level="ERROR", code="UPSTREAM_TIMEOUT", start="09:15:10", end="10:53:00", rate=1.6,
                 msg="504 from checkout-service on POST /v1/payments"),
            dict(service="billing-api", level="WARN", code="SUBSCRIPTION_PAYMENT_PENDING", start="09:17:00", end="10:55:00", rate=0.5,
                 msg="renewal payment confirmation not received subscription={sub}"),
        ],
        herrings=[dict(service="notifications-service", level="WARN", code="EMAIL_RETRY_BACKOFF", start="07:51:00", end="08:20:00",
                       rate=0.5, msg="email retry backoff engaged queue_depth={n}")],
        lone_errors=[("07:32:10", "billing-api", "DB_CONNECTION_RESET", "connection reset by peer, reconnected in 40ms")],
        scatter=[("checkout-service", "WARN", "CARD_DECLINED", "card declined by issuer decline_code=do_not_honor payment_id={pay}", 5),
                 ("billing-api", "WARN", "SLOW_QUERY", "query took {n}ms on invoices table", 3)],
    ),
    "login_outage": dict(
        date="2026-03-16", id_base=2001, seed=22,
        deploys=[
            ("06:30", "billing-api", "v4.9.2", "Update invoice email template"),
            ("08:01", "auth-service", "v6.1.0", "Rotate JWT signing key; new key id not yet published to the key endpoint"),
            ("09:42", "auth-service", "v6.1.1", "Publish the new signing key to the key endpoint"),
        ],
        cause=1, fix=2, herring_deploys=[0],
        root=dict(service="auth-service", level="ERROR", code="TOKEN_SIGNATURE_INVALID", start="08:02:41", end="09:42:00",
                  rate=1.0, msg="JWT signature verification failed: unknown key id kid=2026-03-b user={usr}"),
        symptoms=[
            dict(service="web-gateway", level="ERROR", code="UPSTREAM_401", start="08:02:50", end="09:43:00", rate=2.4,
                 msg="401 from auth-service on GET /v1/session"),
            dict(service="checkout-service", level="WARN", code="SESSION_REJECTED", start="08:05:00", end="09:43:00", rate=0.6,
                 msg="session token rejected for user={usr}"),
        ],
        herrings=[dict(service="billing-api", level="WARN", code="TEMPLATE_CACHE_MISS", start="06:31:00", end="07:10:00",
                       rate=0.4, msg="invoice template cache miss template=email_v2")],
        lone_errors=[("07:12:20", "notifications-service", "SMTP_TEMPFAIL", "temporary SMTP failure, retried successfully")],
        scatter=[("checkout-service", "WARN", "CARD_DECLINED", "card declined by issuer decline_code=do_not_honor payment_id={pay}", 4),
                 ("billing-api", "WARN", "SLOW_QUERY", "query took {n}ms on invoices table", 3)],
    ),
    "invoice_outage": dict(
        date="2026-03-19", id_base=3001, seed=33,
        deploys=[
            ("06:20", "web-gateway", "v5.2.1", "Tune connection pool size"),
            ("08:40", "auth-service", "v6.1.2", "Change default session cookie flags"),
            ("10:03", "billing-api", "v4.10.0", "Lower PDF render worker memory limit from 1024MB to 256MB"),
            ("11:32", "billing-api", "v4.10.1", "Restore PDF render worker memory limit to 1024MB"),
        ],
        cause=2, fix=3, herring_deploys=[1],
        root=dict(service="billing-api", level="ERROR", code="PDF_RENDER_OOM", start="10:04:17", end="11:32:00", rate=1.1,
                  msg="render worker killed: out of memory (limit 256MB) invoice={inv}"),
        symptoms=[
            dict(service="notifications-service", level="ERROR", code="EMAIL_ATTACHMENT_MISSING", start="10:05:00", end="11:33:00",
                 rate=1.5, msg="invoice email sent without PDF attachment invoice={inv}"),
            dict(service="web-gateway", level="WARN", code="SLOW_RESPONSE", start="10:04:40", end="11:34:00", rate=1.0,
                 msg="GET /v1/invoices/{inv}/pdf took 12004ms"),
        ],
        herrings=[dict(service="auth-service", level="WARN", code="COOKIE_SAMESITE_DEFAULTED", start="08:41:00", end="09:20:00",
                       rate=0.4, msg="session cookie SameSite defaulted to Lax")],
        lone_errors=[("09:20:35", "auth-service", "REDIS_TIMEOUT", "cache read timed out after 200ms, fell back to database")],
        scatter=[("checkout-service", "WARN", "CARD_DECLINED", "card declined by issuer decline_code=do_not_honor payment_id={pay}", 5),
                 ("billing-api", "WARN", "SLOW_QUERY", "query took {n}ms on invoices table", 2)],
    ),
    "control_no_outage": dict(
        date="2026-03-24", id_base=4001, seed=44,
        deploys=[
            ("06:15", "web-gateway", "v5.2.2", "Update footer copy"),
            ("08:10", "notifications-service", "v2.4.2", "Fix typo in welcome email"),
            ("11:00", "billing-api", "v4.10.2", "Add currency symbol to invoice summary"),
        ],
        cause=None, fix=None, herring_deploys=[0, 1, 2],
        root=None, symptoms=[], herrings=[],
        lone_errors=[("07:41:10", "web-gateway", "UPSTREAM_RESET", "upstream connection reset, retried once"),
                     ("09:05:55", "billing-api", "DB_CONNECTION_RESET", "connection reset by peer, reconnected in 35ms")],
        scatter=[("auth-service", "WARN", "TOKEN_EXPIRED", "access token expired user={usr}", 4),
                 ("billing-api", "WARN", "PDF_RENDER_RETRY", "render retried once invoice={inv}", 1),
                 ("checkout-service", "WARN", "CARD_DECLINED", "card declined by issuer decline_code=insufficient_funds payment_id={pay}", 6)],
    ),
}


def at(date: str, clock: str) -> datetime:
    clock = clock if clock.count(":") == 2 else clock + ":00"
    return datetime.fromisoformat(f"{date}T{clock}").replace(tzinfo=timezone.utc)


def iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def fill(message: str, rng: random.Random) -> str:
    return (message.replace("{pay}", f"pay_{rng.randrange(10**7, 10**8)}")
            .replace("{sub}", f"sub_{rng.randrange(10**6, 10**7)}")
            .replace("{inv}", f"inv_{rng.randrange(10**6, 10**7)}")
            .replace("{usr}", f"usr_{rng.randrange(10**5, 10**6)}")
            .replace("{n}", str(rng.randrange(150, 900))))


def rate_events(rng, date, spec):
    """Events for one pattern, spread minute by minute between its start and end."""
    start, end = at(date, spec["start"]), at(date, spec["end"])
    rate, events = spec["rate"], []
    minute = start.replace(second=0)
    while minute < end:
        count = int(rate) + (1 if rng.random() < rate - int(rate) else 0)
        for _ in range(count):
            moment = minute + timedelta(seconds=rng.randrange(60))
            if start < moment < end:
                events.append((moment, spec["service"], spec["level"], spec["code"], fill(spec["msg"], rng)))
        minute += timedelta(minutes=1)
    return events


def build_logs(rng, config):
    date, events = config["date"], []
    # Normal traffic: a little INFO noise from every service all day
    minute, end = at(date, DAY_START), at(date, DAY_END)
    while minute < end:
        for service, paths in SERVICE_PATHS.items():
            if rng.random() < 0.12:
                moment = minute + timedelta(seconds=rng.randrange(60))
                events.append((moment, service, "INFO", "REQUEST_OK", f"{rng.choice(paths)} 200 {rng.randrange(18, 240)}ms"))
        minute += timedelta(minutes=1)
    span = int((end - at(date, "06:30:00")).total_seconds()) - 3600
    for service, level, code, msg, count in config["scatter"]:
        for _ in range(count):
            moment = at(date, "06:30:00") + timedelta(seconds=rng.randrange(span))
            events.append((moment, service, level, code, fill(msg, rng)))
    for clock, service, code, msg in config["lone_errors"]:
        events.append((at(date, clock), service, "ERROR", code, msg))
    for spec in config["herrings"]:
        events += rate_events(rng, date, spec)
    if config["root"]:
        root = config["root"]
        events.append((at(date, root["start"]), root["service"], root["level"], root["code"], fill(root["msg"], rng)))
        events += rate_events(rng, date, root)
        for spec in config["symptoms"]:
            events.append((at(date, spec["start"]), spec["service"], spec["level"], spec["code"], fill(spec["msg"], rng)))
            events += rate_events(rng, date, spec)
    events.sort(key=lambda event: event[0])
    return [dict(id=f"L-{number:06d}", ts=iso(moment), service=service, level=level, code=code, message=message, region=REGION)
            for number, (moment, service, level, code, message) in enumerate(events, start=1)]


def build_scenario(name, config):
    date = config["date"]
    ordered = sorted(TICKETS[name], key=lambda ticket: ticket["time"])
    tickets, key_tags = [], {}
    for index, ticket in enumerate(ordered):
        ticket_id = f"T-{config['id_base'] + index}"
        key_tags[ticket_id] = ticket
        tickets.append(dict(id=ticket_id, created_at=iso(at(date, ticket["time"])), customer=ticket["customer"],
                            customer_id=f"C-{config['id_base'] * 3 + index * 7}", plan=ticket["plan"], channel=ticket["channel"],
                            subject=ticket["subject"], body=ticket["body"]))
    logs = build_logs(random.Random(config["seed"]), config)
    deploys = [dict(id=f"d-{config['id_base'] * 2 + number}", ts=iso(at(date, clock)), service=service, version=version,
                    change_summary=summary)
               for number, (clock, service, version, summary) in enumerate(config["deploys"], start=1)]

    def ids_with(*tags):
        return [tid for tid, ticket in key_tags.items() if ticket["tag"] in tags]

    answer_key = dict(
        scenario=name,
        has_incident=config["root"] is not None,
        incident=None,
        decoy_ticket_ids=ids_with("decoy", "dispute"),
        needs_human_ticket_ids=ids_with("sensitive", "dispute"),
        not_covered_ticket_ids=ids_with("not_covered"),
        partially_covered_ticket_ids=ids_with("partial"),
        expected_categories={tid: ticket["category"] for tid, ticket in key_tags.items()},
        expected_kb={tid: ticket["kb"] for tid, ticket in key_tags.items() if ticket["kb"]},
    )
    if config["root"]:
        root = config["root"]
        first_root_line = next(line for line in logs if line["service"] == root["service"] and line["code"] == root["code"])
        answer_key["incident"] = dict(
            affected_ticket_ids=ids_with("outage"),
            root_cause_service=root["service"],
            root_cause_code=root["code"],
            root_cause_log_id=first_root_line["id"],
            first_error_time=first_root_line["ts"],
            causal_deploy_id=deploys[config["cause"]]["id"],
            fix_deploy_id=deploys[config["fix"]]["id"],
            fix_time=deploys[config["fix"]]["ts"],
            red_herring_deploy_ids=[deploys[number]["id"] for number in config["herring_deploys"]],
            symptom_services=[spec["service"] for spec in config["symptoms"]],
        )
    return tickets, logs, deploys, answer_key


def write_json(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    for name, config in SCENARIOS.items():
        tickets, logs, deploys, answer_key = build_scenario(name, config)
        folder = ROOT / "data" / "scenarios" / name
        write_json(folder / "tickets.json", tickets)
        write_json(folder / "deploys.json", deploys)
        (folder / "logs.jsonl").write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in logs), encoding="utf-8")
        write_json(ROOT / "evaluation" / "answer_keys" / f"{name}.json", answer_key)
        incident = answer_key["incident"]
        print(f"{name}: {len(tickets)} tickets, {len(logs)} log lines, {len(deploys)} deploys, "
              f"{len(incident['affected_ticket_ids']) if incident else 0} outage tickets")


if __name__ == "__main__":
    main()
