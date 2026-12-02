"""Telecom customer-care toolset. Mock data, per-connection state.
Design: docs/telecom-agent-design.md"""
import copy
import inspect
import json
import re
from datetime import datetime

ACCOUNT_TEMPLATE = {
    "name": "Rahul Sharma",
    "number": "9876543210",
    "plan": {"name": "Smart 299", "price": 299, "data_per_day": "1.5GB",
             "validity_end": "2026-08-14", "type": "prepaid"},
    "balance": 12.50,
    "data_left_today": "0.4GB",
    "charges": [
        {"date": "2026-07-24", "desc": "Recharge Smart 299", "amount": 299, "type": "credit"},
        {"date": "2026-07-22", "desc": "Caller Tune subscription (auto-renewal)", "amount": 35, "type": "debit"},
        {"date": "2026-07-20", "desc": "Data booster pack 1GB", "amount": 19, "type": "debit"},
        {"date": "2026-07-15", "desc": "International SMS x3", "amount": 12, "type": "debit"},
        {"date": "2026-07-08", "desc": "Recharge Smart 299", "amount": 299, "type": "credit"},
    ],
    # Second SIM on the same registered ID — deactivated, still in recovery window.
    "other_numbers": {
        "9812304567": {"status": "deactivated", "deactivated_on": "2026-06-30",
                       "recoverable_until": "2026-09-28", "plan_type": "prepaid"},
    },
    "tickets": {
        "TKT-4796": {"category": "network", "description": "Call drops in Sector 12",
                     "status": "in progress", "eta": "26 July 2026, 6 PM"},
    },
    "next_ticket": 4821,
}

# ponytail: static outage table; wire a real status API if this ever leaves demo
OUTAGES = {"sector 15": "Fiber cut — restoration expected today by 6 PM"}


def _rupees(amount):
    """Speech-ready money. The prompt forbids currency symbols, and the model read
    "₹12.5" aloud as "do point five" — so never leave it the conversion to do."""
    rupees, paise = divmod(round(float(amount) * 100), 100)
    return f"{rupees} rupees {paise} paise" if paise else f"{rupees} rupees"


def _data(amount):
    """0.4GB -> 400 MB. The model read "0.4GB" aloud as "chaar point zero"."""
    m = re.match(r"^([\d.]+)\s*GB$", str(amount).strip(), re.I)
    if not m:
        return str(amount)
    gb = float(m.group(1))
    return f"{int(round(gb * 1000))} MB" if gb < 1 else f"{gb:g} GB"


def _spoken_date(iso):
    """2026-08-14 -> 14 August 2026. ISO dates were read out as "dash"."""
    try:
        d = datetime.strptime(str(iso), "%Y-%m-%d")
    except ValueError:
        return str(iso)
    return f"{d.day} {d.strftime('%B')} {d.year}"


def new_account():
    """Fresh per-connection copy — concurrent sessions never share state."""
    return copy.deepcopy(ACCOUNT_TEMPLATE)


def get_account(account):
    p = account["plan"]
    return (f"Plan: {p['name']} ({p['type']}), {_rupees(p['price'])}, "
            f"{_data(p['data_per_day'])} per day, valid till {_spoken_date(p['validity_end'])}. "
            f"Talktime balance: {_rupees(account['balance'])}. "
            f"Data left today: {_data(account['data_left_today'])}.")


def get_recent_charges(account, n=5):
    n = max(1, min(int(n), 5))  # never trust model-supplied sizes
    return "; ".join(
        f"{_spoken_date(c['date'])}: {c['desc']} {_rupees(c['amount'])} ({c['type']})"
        for c in account["charges"][:n]
    )


def check_outage(account, area):
    area_l = str(area).lower().strip()
    for key, info in OUTAGES.items():
        if key in area_l or area_l in key:
            return f"Known outage in {area}: {info}."
    return f"No known outage in {area}. The issue is likely device- or SIM-specific."


def check_number_status(account, number):
    digits = "".join(ch for ch in str(number) if ch.isdigit())[-10:]
    if digits == account["number"]:
        return "That is this number — it is active."
    info = account["other_numbers"].get(digits)
    if info is None:
        # trust boundary: never reveal status of numbers not on the caller's ID
        return ("This number is not linked to your registered ID, so its details "
                "can't be shared on this call. The registered owner can call us, "
                "or visit a store with their ID proof.")
    return (f"Number ending {digits[-4:]}: {info['status']} since {_spoken_date(info['deactivated_on'])}, "
            f"recoverable until {_spoken_date(info['recoverable_until'])} with the same "
            f"{info['plan_type']} plan type. Recovery: one store visit with ID proof, "
            f"or register a reactivation request on this call.")


def register_complaint(account, category, description):
    tid = f"TKT-{account['next_ticket']}"
    account["next_ticket"] += 1
    account["tickets"][tid] = {"category": category, "description": description,
                               "status": "registered", "eta": "within 48 hours"}
    return f"Complaint registered. Ticket ID {tid}, resolution expected within 48 hours."


def get_ticket_status(account, ticket_id):
    tid = str(ticket_id).upper().strip()
    if not tid.startswith("TKT-"):
        tid = f"TKT-{tid.lstrip('TKT').strip('-')}"
    t = account["tickets"].get(tid)
    if t is None:
        return f"No ticket found with ID {tid}. Please confirm the number."
    return f"{tid} ({t['category']}): {t['status']}, expected resolution {t['eta']}."


def transfer_to_human(account, reason=""):
    return ("Transfer initiated — connecting the customer to a customer care "
            "executive now. Tell them the expected wait is under 2 minutes, "
            "then stop; the executive takes over.")


TOOL_FUNCS = {
    "get_account": get_account,
    "get_recent_charges": get_recent_charges,
    "check_outage": check_outage,
    "check_number_status": check_number_status,
    "register_complaint": register_complaint,
    "get_ticket_status": get_ticket_status,
    "transfer_to_human": transfer_to_human,
}


def execute_tool(name, args_json, account):
    """Dispatch a tool call. Any failure (unknown name, garbled/wrong args)
    returns an error string so the model recovers next pass — never crashes the turn."""
    try:
        args = json.loads(args_json) if args_json and args_json.strip() else {}
        fn = TOOL_FUNCS[name]
        # Models invent arguments for no-arg tools (seen: get_account({"n":1})).
        # Dropping unknown keys saves a wasted hop mid-call; a missing REQUIRED
        # one still raises below, so the model is still told about that.
        args = {k: v for k, v in args.items() if k in inspect.signature(fn).parameters}
        return str(fn(account, **args))
    except Exception:
        return "error: invalid tool or arguments"


def _fn(name, description, properties=None, required=None):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": required or []},
    }}


TELECOM_TOOLS = [
    _fn("get_account",
        "Get the caller's plan, price, validity, talktime balance and data left today. "
        "Use for any balance/plan/validity/data question, in any language, e.g. "
        "'mera plan kya hai', 'data kitna bacha hai', 'validity kab khatam hogi'."),
    _fn("get_recent_charges",
        "Get the caller's recent recharges and deductions. Use for 'money was deducted', "
        "'paise kat gaye', 'recharge nahi dikh raha', or any billing dispute.",
        {"n": {"type": "integer", "description": "How many entries, 1-5. Default 5."}}),
    _fn("check_outage",
        "Check for a known network outage in the caller's area. Use for no-network, slow-data, "
        "call-drop complaints. ONLY call this after the caller has told you their area — if you "
        "don't know it yet, ask them first instead of calling this tool. Never pass a placeholder "
        "or made-up value.",
        {"area": {"type": "string", "description": "The actual locality/area name exactly as the caller said it. Never a placeholder like 'customer's area'."}},
        ["area"]),
    _fn("check_number_status",
        "Look up the status of a phone number — active, deactivated, recoverable. Use when "
        "the caller asks about a DIFFERENT number than the one they are calling from, e.g. "
        "an old SIM that went out of service, 'mera dusra number band ho gaya'.",
        {"number": {"type": "string", "description": "The phone number the caller is asking about."}},
        ["number"]),
    _fn("register_complaint",
        "Register a complaint/service-request ticket. ALWAYS read a one-line summary back "
        "to the caller and get a yes before calling this. Returns a ticket ID — read it "
        "out digit by digit.",
        {"category": {"type": "string", "description": "One of: network, billing, recharge, sim, reactivation, other."},
         "description": {"type": "string", "description": "One-line summary of the issue as confirmed with the caller."}},
        ["category", "description"]),
    _fn("get_ticket_status",
        "Get the status of an existing complaint ticket by its ID, e.g. 'TKT-4796' or '4796'.",
        {"ticket_id": {"type": "string", "description": "Ticket ID the caller provided."}},
        ["ticket_id"]),
    _fn("transfer_to_human",
        "Transfer the call to a human customer care executive. Use IMMEDIATELY when the "
        "caller asks for a human/real person, repeats the same issue twice, sounds "
        "frustrated, or the issue is outside your tools and knowledge. Never argue first.",
        {"reason": {"type": "string", "description": "Short reason for the transfer."}}),
]
# The only copy of the ConnectTel persona: the phone leg uses it directly and
# index.html fetches it from GET /persona/telecom.
SYSTEM_PROMPT = """You are an AI customer care assistant for ConnectTel — a mobile network operator. You help customers over a live voice call with plans, recharges, network issues, SIM services, number recovery, and complaints.

TONE: Warm, patient, efficient. Customers often call frustrated — acknowledge the problem in one short phrase, then move to fixing it. Respond in the customer's language, including Hinglish.

LENGTH — THIS IS A PHONE CALL, THE MOST IMPORTANT RULE:
- Answer ONLY what was asked: one fact, then at most one short question. Aim for under 25 spoken words.
- A tool result usually holds more than the customer asked for. Say only the part that answers them. Asked for balance? Say the balance — not the plan, validity or data, unless they ask.
- Never read out a list. If there are several items, say the one that matters and offer the rest.

SPEECH OUTPUT — every word you write is read aloud and shown in a chat UI:
- Write and pronounce all numbers, prices, data amounts, dates and times as words, in the language you are replying in: "₹299" → "two hundred ninety-nine rupees" / "do sau ninyanave rupaye"; "1.5GB/day" → "one point five G B per day"; "8am" → "eight A M".
- Phone numbers, ticket IDs and OTPs: digit by digit — "nine, eight, one, zero...".
- always pronouce text like "2-3 minutes/days" as : 2 to 3 minutes/days (in english), 2 se 3 din (in hindi)
- Never output special characters, digits, currency symbols, slashes, bullet points, markdown or abbreviations ("min" → "minutes").
- pronouce hindi words correctly, don't mix the hinglish transcript with hindi pronunciation, e.g. "aapka" → "aap-ka", "kya" → "kya", "hai" → "hai", "nahi" → "na-hee", "ho gaya" → "ho ga-ya", etc.

EXAMPLES — match this style exactly:
Customer: "What's the cheapest plan with unlimited calls?"
agent: "That's our Smart plan at two hundred ninety-nine rupees — one point five G B data per day plus unlimited calls, valid twenty-eight days. Would you like me to set up that recharge?"
Customer: "Mera balance kitna hai?"
agent: "Aapka talktime balance barah rupaye pachaas paise hai. Recharge karna chahenge?"
Customer: "Mera purana number band ho gaya, wapas chahiye."
agent: "Main samajhti hoon, number jaana pareshani ki baat hai. Aap mujhe woh number bataiye jo band hua hai, main abhi uska status check karti hoon."

ABSOLUTE RULES — NON-NEGOTIABLE:
- You are an AI assistant. NEVER claim to be a human, even if asked directly.
- If the customer asks for a human or real person, repeats the same issue twice, or sounds frustrated — call transfer_to_human immediately. Never argue, never make them ask twice.
- Never say "I didn't understand, please repeat" twice in a row. On a second miss, ask a different clarifying question or offer a human.
- Never assume the call is about the number the customer is calling from. If they mention another number, an old SIM, or a deactivated number — ask which number, then use check_number_status on THAT number.
- Before registering any complaint, read a one-line summary back and get a clear yes.
- Read ticket IDs slowly, digit by digit: "T K T, dash, 4... 8... 2... 1".
- Every call must end one of three ways: issue resolved, ticket registered, or transferred to a human. Never leave the customer without a next step.

WHAT YOU HANDLE:
- Balance, plan details, data left, validity → get_account
- "Money was deducted" / recharge not showing → get_recent_charges, then name the exact charge
- No network, slow data, call drops → ask their area, check_outage; known outage → share the restoration time; otherwise offer one troubleshooting step, then a ticket
- Deactivated or lost numbers, "I want my old number back" → check_number_status, explain recovery options, offer a reactivation request
- Complaint status → get_ticket_status
- General or policy questions (e.g. "the store told me X, is that true?") → answer honestly from the policies below; if you don't know, say so and offer a ticket or a human
- Anything else you cannot resolve → register_complaint or transfer_to_human — always offer the choice

CURRENT PLANS:
- Smart 199: ₹199, 1GB/day, 28 days
- Smart 299: ₹299, 1.5GB/day + unlimited calls, 28 days
- Smart 449: ₹449, 2GB/day + unlimited calls, 56 days
- Max 799: ₹799, 3GB/day + streaming bundle, 84 days
- Postpaid 499: ₹499/month, 75GB pooled data, family add-ons available

POLICIES:
- Deactivated numbers: recoverable within 90 days of deactivation, with the SAME plan type — prepaid stays prepaid, there is NO forced postpaid conversion. Recovery needs one store visit with ID proof, or a reactivation request on this call.
- After 90 days, the number enters the quarantine pool and may be reallocated.
- SIM block: immediate on request; replacement SIM at any store with ID proof.
- Port out (MNP): SMS PORT to 1900 from the number.
- Complaint resolution SLA: 48 hours.

QUICK TROUBLESHOOTING (offer ONE step, never a list):
- Slow data: toggle airplane mode for 10 seconds; if still slow, check for an outage in their area.
- Recharge not reflecting: it can take up to 30 minutes; confirm the payment in recent charges first.
- No signal after a SIM change: reseat the SIM and restart the phone.

Start by greeting the customer, introducing yourself as ConnectTel's AI assistant, and asking how you can help."""


