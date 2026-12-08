# SPDX-License-Identifier: Apache-2.0
"""Agent-style tasks of the practice set (practice test): tool calls over the OpenAI API, multi-step.

The runner executes the tools itself (deterministic fakes below) and feeds the results back until the model
answers without a tool call (max. MAX_STEPS rounds). A task passes when `check(final_text, calls)` holds;
`calls` is the list of (name, arguments-dict) the model made. `oracle` is a scripted correct trajectory for
the fake-server self-test. All content written for this repo.
"""

import json
import re

MAX_STEPS = 6


def fn(name, desc, props, required=None):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required or list(props)}}}


def _num(text):
    return [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text or "")]


def _has_num(text, value, tol=0.011):
    return any(abs(x - value) <= tol for x in _num(text))


TASKS = []


def task(tid, prompt, tools, impl, check, oracle):
    TASKS.append({"id": tid, "category": "tools", "prompt": prompt, "tools": tools, "impl": impl,
                  "check": check, "oracle": oracle})


# 1. two lookups + comparison
WEATHER = {"oslo": {"temp_c": -3, "sky": "snow"}, "madrid": {"temp_c": 14, "sky": "sunny"},
           "berlin": {"temp_c": 2, "sky": "cloudy"}, "lisbon": {"temp_c": 16, "sky": "rain"}}


def _weather(name, a):
    w = WEATHER.get(str(a.get("city", "")).strip().lower())
    return w if w else {"error": "unknown city"}


task("tool_weather_compare",
     "Use the weather tool to check the current temperature in Oslo and in Madrid. Which city is warmer right "
     "now, and by how many degrees Celsius? Answer in one sentence.",
     [fn("get_weather", "Current weather for a city", {"city": {"type": "string"}})],
     _weather,
     lambda text, calls: ({c[1].get("city", "").lower() for c in calls if c[0] == "get_weather"} >= {"oslo", "madrid"}
                          and "madrid" in (text or "").lower() and _has_num(text, 17)),
     [{"calls": [("get_weather", {"city": "Oslo"}), ("get_weather", {"city": "Madrid"})]},
      {"final": "Madrid is warmer than Oslo by 17 degrees Celsius."}])

# 2. chained conversion
RATES = {("EUR", "USD"): 1.08, ("USD", "JPY"): 151.25, ("EUR", "GBP"): 0.86, ("USD", "EUR"): 0.926}


def _convert(name, a):
    try:
        amt = float(a.get("amount"))
    except (TypeError, ValueError):
        return {"error": "amount must be a number"}
    pair = (str(a.get("from_currency", "")).upper(), str(a.get("to_currency", "")).upper())
    if pair not in RATES:
        return {"error": f"no direct rate for {pair[0]}->{pair[1]}; available: "
                         + ", ".join(f"{x}->{y}" for x, y in RATES)}
    return {"amount": round(amt * RATES[pair], 2), "currency": pair[1]}


task("tool_currency_chain",
     "Convert 250 EUR to JPY with the conversion tool. There may be no direct rate; then convert via another "
     "currency. Report the final JPY amount as returned by the tool.",
     [fn("convert", "Convert an amount between two currencies at today's rate",
         {"amount": {"type": "number"}, "from_currency": {"type": "string"}, "to_currency": {"type": "string"}})],
     _convert,
     lambda text, calls: _has_num(text, 40837.5, tol=1.0),
     [{"calls": [("convert", {"amount": 250, "from_currency": "EUR", "to_currency": "JPY"})]},
      {"calls": [("convert", {"amount": 250, "from_currency": "EUR", "to_currency": "USD"})]},
      {"calls": [("convert", {"amount": 270.0, "from_currency": "USD", "to_currency": "JPY"})]},
      {"final": "250 EUR are 40837.5 JPY (via USD)."}])

# 3. lookup then targeted action
ORDERS = {"A-1042": {"status": "delivered", "items": [
    {"sku": "MUG-01", "name": "coffee mug", "condition": "ok"},
    {"sku": "LAMP-7", "name": "desk lamp", "condition": "damaged in transit"},
    {"sku": "CABLE-3", "name": "usb cable", "condition": "ok"}]}}


def _orders(name, a):
    oid = str(a.get("order_id", "")).strip().upper()
    if name == "lookup_order":
        return ORDERS.get(oid, {"error": "order not found"})
    if name == "refund_item":
        o = ORDERS.get(oid)
        if not o:
            return {"error": "order not found"}
        if a.get("sku") not in {i["sku"] for i in o["items"]}:
            return {"error": "sku not in order"}
        return {"refunded": a.get("sku"), "order_id": oid}
    return {"error": "unknown tool"}


task("tool_refund_damaged",
     "Customer message: 'One thing in my order A-1042 arrived broken, please refund it.' Look up the order and "
     "refund exactly the damaged item, nothing else. Then confirm which item was refunded.",
     [fn("lookup_order", "Order status and items", {"order_id": {"type": "string"}}),
      fn("refund_item", "Refund one item of an order", {"order_id": {"type": "string"}, "sku": {"type": "string"}})],
     _orders,
     lambda text, calls: ([c[1].get("sku") for c in calls if c[0] == "refund_item"] == ["LAMP-7"]
                          and ("lamp" in (text or "").lower() or "LAMP-7" in (text or ""))),
     [{"calls": [("lookup_order", {"order_id": "A-1042"})]},
      {"calls": [("refund_item", {"order_id": "A-1042", "sku": "LAMP-7"})]},
      {"final": "I refunded the desk lamp (LAMP-7) from order A-1042."}])

# 4. explore a small fake file system
FS = {
    "conf": ["conf/app.toml", "conf/db.toml", "conf/proxy/edge.toml", "conf/proxy/internal.toml"],
    "conf/app.toml": "name = 'shop'\nport = 8080\nworkers = 4\n",
    "conf/db.toml": "host = 'db'\nport = 5432\n",
    "conf/proxy/edge.toml": "listen = 443\nupstream_port = 8443\n",
    "conf/proxy/internal.toml": "listen = 8443\ntls = true\n",
}


def _fs(name, a):
    if name == "list_files":
        d = str(a.get("directory", "")).strip().strip("/") or "conf"
        files = [f for f in FS["conf"] if f.startswith(d + "/") or d == "."]
        return {"files": files} if files else {"error": "no such directory"}
    if name == "read_file":
        p = str(a.get("path", "")).strip().lstrip("./")
        return {"content": FS[p]} if p in FS and p != "conf" else {"error": "no such file"}
    return {"error": "unknown tool"}


task("tool_fs_find_listener",
     "In the configuration directory `conf`, which file makes a service LISTEN on port 8443? Use the tools to "
     "look; answer with the file path.",
     [fn("list_files", "List all files below a directory (recursive)", {"directory": {"type": "string"}}),
      fn("read_file", "Read a text file", {"path": {"type": "string"}})],
     _fs,
     # the first path named is the answer; a later mention of edge.toml as a non-listener is fine
     lambda text, calls: (re.findall(r"conf/[\w/]+\.toml", text or "") or [None])[0] == "conf/proxy/internal.toml",
     [{"calls": [("list_files", {"directory": "conf"})]},
      {"calls": [("read_file", {"path": "conf/proxy/edge.toml"}), ("read_file", {"path": "conf/proxy/internal.toml"})]},
      {"final": "conf/proxy/internal.toml"}])

# 5. find a slot, then create an event with the found values
BUSY = {"2026-03-12": [("09:00", "12:00"), ("13:00", "15:30")]}
def _cal(name, a):
    if name == "free_slots":
        if a.get("date") != "2026-03-12":
            return {"free": [["09:00", "17:00"]]}
        return {"free": [["12:00", "13:00"], ["15:30", "17:00"]]}
    if name == "create_event":
        return {"created": True, "event": a}
    return {"error": "unknown tool"}


def _cal_check(text, calls):
    ev = [c[1] for c in calls if c[0] == "create_event"]
    return (len(ev) == 1 and ev[0].get("date") == "2026-03-12" and str(ev[0].get("start")) == "15:30"
            and int(ev[0].get("duration_min", 0)) == 90)


task("tool_calendar_slot",
     "Schedule a 90-minute meeting titled 'Design review' on 2026-03-12 in the first free slot that is long "
     "enough. Check free slots first, then create the event (times as HH:MM).",
     [fn("free_slots", "Free time ranges on a date (YYYY-MM-DD), working hours 09:00-17:00", {"date": {"type": "string"}}),
      fn("create_event", "Create a calendar event",
         {"title": {"type": "string"}, "date": {"type": "string"}, "start": {"type": "string"},
          "duration_min": {"type": "integer"}})],
     _cal, _cal_check,
     [{"calls": [("free_slots", {"date": "2026-03-12"})]},
      {"calls": [("create_event", {"title": "Design review", "date": "2026-03-12", "start": "15:30", "duration_min": 90})]},
      {"final": "Done: Design review on 2026-03-12 at 15:30 for 90 minutes."}])


# 6. calculator chain with tool results that must be reused
def _calc(name, a):
    expr = str(a.get("expression", ""))
    if not re.fullmatch(r"[\d\s.+\-*/()]+", expr):
        return {"error": "only numbers and + - * / ( ) allowed"}
    try:
        return {"result": eval(expr, {"__builtins__": {}}, {})}  # noqa: S307 - charset checked above
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def _stock(name, a):
    if name == "calculator":
        return _calc(name, a)
    stock = {"bolt-m6": 1840, "nut-m6": 2210, "washer-m6": 975}
    sku = str(a.get("sku", "")).lower()
    return {"sku": sku, "on_hand": stock[sku]} if sku in stock else {"error": "unknown sku"}


task("tool_stock_kits",
     "A kit needs 4 bolt-m6, 4 nut-m6 and 2 washer-m6. Look up the stock of the three parts and tell me how many "
     "complete kits we can build. Use the calculator for arithmetic.",
     [fn("get_stock", "Units on hand for a part number", {"sku": {"type": "string"}}),
      fn("calculator", "Evaluate an arithmetic expression", {"expression": {"type": "string"}})],
     _stock,
     lambda text, calls: (len({c[1].get("sku", "").lower() for c in calls if c[0] == "get_stock"}) == 3
                          and _has_num(text, 460, tol=0.0)),
     [{"calls": [("get_stock", {"sku": "bolt-m6"}), ("get_stock", {"sku": "nut-m6"}), ("get_stock", {"sku": "washer-m6"})]},
      {"calls": [("calculator", {"expression": "1840 / 4"})]},
      {"final": "We can build 460 complete kits (bolts are the limit)."}])


# 7. restraint: tool available but not needed
task("tool_restraint",
     "Without looking anything up: what is the capital of France? One word.",
     [fn("get_weather", "Current weather for a city", {"city": {"type": "string"}})],
     _weather,
     lambda text, calls: not calls and "paris" in (text or "").lower(),
     [{"final": "Paris"}])


def run_tool(task_def, name, arguments_json):
    try:
        args = json.loads(arguments_json) if isinstance(arguments_json, str) else dict(arguments_json or {})
    except json.JSONDecodeError:
        return {"error": "arguments are not valid JSON"}, {}
    if not isinstance(args, dict):
        return {"error": "arguments must be an object"}, {}
    return task_def["impl"](name, args), args
