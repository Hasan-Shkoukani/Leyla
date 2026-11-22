# AGENT TECHNICAL AUDIT: Example Flowers sales agent ("Leila / Leyla")

Read-only audit of `/home/hasan/Desktop/flowers-agent` (no git repository, so no history; 14,597 lines of Python/HTML; `tests/test_core.py` has 281 tests). Nothing was optimised or changed. Numbers marked *measured* come from `introspect.py` run on this machine (temp state, real catalog); numbers marked *recorded* come from earlier live runs in the same working session and are quoted from that conversation, not re-measured here.

## 1. What the system is
A FastAPI service running a flower shop's sales assistant on **WhatsApp (Cloud API) and Telegram**, an **admin dashboard** (single-page vanilla JS) and an **owner assistant** (a second LLM agent the owners talk to). Customers chat; the agent searches the catalog, builds orders, collects the delivery form, and routes every decision to the owners. Payment is a manual bank transfer confirmed by the owners.

## 2. Architecture and files
| File | Lines | Role |
|---|---|---|
| `app.py` | 412 | FastAPI: WhatsApp webhook (HMAC), Telegram webhook, `/health`, static pages, startup threads (nightly refresh, backup, morning/Z-report, late-order check, WhatsApp token check) |
| `agent.py` | 3,145 | All LLM code: model clients, `PROMPT`, `make_tools()` (customer tools), `admin_tools()` (owner tools), `run_agent()`, `Debouncer`, `_batch()`, receipts, guards |
| `core.py` | 2,323 | Data layer and business rules: orders CSV, status machine, prices, delivery, change requests, alerts (`alert`, `card`), identity linking, reports, kv store |
| `dashboard.py` | 1,211 | Dashboard REST API (orders, CRM, products, accounts, team, reports, sandbox proxy) |
| `fast.py` | 193 | Code-only answers (greetings, hours) and the pre-search planner `plan_search` |
| `receipt.py` | 123 | Receipt text extraction (OCR hook, PDF, DOCX, text) and amount/account/date checks |
| `docs_pdf.py` | 234 | Quotation, sales order, invoice, report PDFs (English + Turkish) |
| `refresh_catalog.py`, `prices.py`, `build_graph.py`, `scraper/` | | Nightly catalog scrape, price fetch, graph build |
| `dl/` | | Photo matcher (open_clip ViT-B/32 index) |
| `tgbot.py`, `sandbox.py` | 99, 70 | Telegram transport; isolated second instance for the Simulation tab |
| `static/dashboard.html` | 743 | The dashboard (inline JS); Lottie files in `static/assets/lottie/` |

State is **file based**: `orders.csv` (whole file rewritten on every change; `orders.csv.prev` + dated `backups/`), `chat.db` (SQLite: kv, customers, stats), `chats/*.jsonl` (history per customer), `customers.json` (CRM), `prices.json`, `dash_users.json`, `data/graph.json` (279 nodes, 260 products).

### Path of one customer message
1. `app.py` verifies the signature and calls `agent.inbound()` (`agent.py:1557`).
2. `inbound()`: flood check; receipts (image/document, or pasted transfer text while an order waits for payment) are handled **at once by code**; everything else goes to the `Debouncer`.
3. `Debouncer` waits `DEBOUNCE_SECONDS=3` after the last message and merges a customer's messages (per-customer lock).
4. `process_batch` → `_batch` (worker thread): photo rules, Whisper transcription, lead alert, **fast path** (`fast.answer`) or `run_agent()`.
5. `run_agent()` builds the system message, optionally runs a code **pre-search** (`flowers_lookup` before the model), then a LangGraph loop (`agent` ⇄ `tools`, recursion limit 14).
6. Guards: `ungrounded()` blocks TL amounts/links no tool returned (one forced retry, then block + alert), `PROMISE` forces an admin flag; then `reply()`.

```python
class Debouncer:
    def __init__(self, handler, delay=None, on_busy=None):
        self.h, self.delay, self.on_busy, self.buf, self.t, self.locks, self.active = handler, delay, on_busy, {}, {}, {}, 0

    async def add(self, key, item):
        self.buf.setdefault(key, []).append(item)
        if key in self.t:
            self.t[key].cancel()
        self.t[key] = asyncio.create_task(self._wait(key))

    async def _wait(self, key):
        await asyncio.sleep(self.delay if self.delay is not None else float(cfg("DEBOUNCE_SECONDS", "3")))
        items = self.buf.pop(key)
        self.t.pop(key, None)
        lock = self.locks.setdefault(key, asyncio.Lock())
        self.active += 1  # messages (one batch per customer) being answered or waiting for their turn
        try:
            if self.on_busy and self.active > int(cfg("BUSY_MESSAGES", "50")):  # more than 50 at the same moment: say "one moment" now, the answer follows
                await self.on_busy(key, items)
            async with lock:
                await self.h(key, items)
        finally:
            self.active -= 1
```

## 3. LLM configuration (evidence)
`.env`: `OPENAI_MODEL=gpt-5.6-luna`, `OPENAI_REASONING=none`, `FAST_MODEL=` (off), `VISION_MODEL=gpt-4o-mini`, `TRANSCRIBE_MODEL=whisper-1`, `DEBOUNCE_SECONDS=3`, `HISTORY_CHARS=8000`, `VISION_DAILY_CAP=10`.

```python
@functools.lru_cache(maxsize=4)
def _client(model, effort, fast):
    """One client per setting for the whole run: a new one per message meant a new connection and TLS handshake every time. Calls that hang are cut (OPENAI_TIMEOUT) instead of waiting minutes."""
    from langchain_openai import ChatOpenAI
    kw = dict(timeout=float(cfg("OPENAI_TIMEOUT", "25")), max_retries=1)
    if fast:
        return ChatOpenAI(model=model, temperature=0.3, **kw)
    if re.match(r"(gpt-5|gpt-6|o\d)", model):  # reasoning models: no temperature, effort is the knob (low = about the old small-model price)
        return ChatOpenAI(model=model, reasoning_effort=effort, model_kwargs={"prompt_cache_key": "leila-v1"}, **kw)
    return ChatOpenAI(model=model, temperature=0.4, **kw)


def get_llm():
    if LLM is not None:
        return LLM
    return _client(cfg("OPENAI_MODEL", "gpt-6-luna"), cfg("OPENAI_REASONING", "low"), False)


FAST_TOOLS = {"flowers_lookup", "catalog_overview", "count_products", "product_details", "query_knowledge", "business_info_lookup", "delivery_info", "convert_currency", "price_total", "send_photos"}  # read-only: the fast model can look things up but never touch an order
```

* Chat-completions API via `langchain-openai`; one cached client; timeout 25 s; `max_retries=1`; `prompt_cache_key="leila-v1"` for reasoning-family models.
* **Verified constraint:** `gpt-5.6-luna` rejects any `reasoning_effort` other than `none` when function tools are bound (HTTP 400: "Function tools with reasoning_effort are not supported ... use /v1/responses or set reasoning_effort to 'none'"). Raising reasoning needs the Responses API or another model (`gpt-6-luna` + `low` worked earlier).
* A fast-model path exists (`get_fast_llm`, `FAST_TOOLS`) for info-only turns; disabled.
* Other model calls: vision (`_vision`), receipt OCR (`_ocr`), Whisper, and small calls: `speak()`, `payment_message()` (two worded lines), `update_character()`.
* Recorded price: gpt-5.6-luna about $0.20 / $0.02 cached / $1.20 per 1M tokens (in / cached / out).

### The graph (`run_agent`)
```python
    g.add_edge("tools", "agent")
    app = g.compile()
    out = app.invoke({"messages": msgs}, {"recursion_limit": 14})
    if ungrounded(out["messages"]) and not st.get("mute"):  # hallucinated link/price: one forced retry
        out = app.invoke({"messages": out["messages"] + [SystemMessage(
            "Your last draft contained links or TL amounts that no tool returned. Use flowers_lookup / price_total now and rewrite the reply using ONLY numbers the tools return (never add or multiply yourself).")]},
            {"recursion_limit": 14})
    ans = ctext(out["messages"][-1])
    for m in out["messages"]:  # visible in the test page's live feed: what the agent actually did
        if m.type == "ai" and getattr(m, "tool_calls", None):
            core.log("tools: " + "; ".join(f"{c['name']}({json.dumps(c['args'], ensure_ascii=False)[:160]})" for c in m.tool_calls))
        elif m.type == "tool" and m.name in ("query_knowledge", "flowers_lookup"):
            core.log(f"  {m.name} -> {str(m.content)[:200]}")
    if st.get("mute"):
```

## 4. Token budget per customer turn (*measured*, tiktoken o200k_base)
| Part | Tokens |
|---|---|
| Fixed system prompt (`PROMPT` + persona + date stamp) | 6,445 |
| Customer tool schemas (sent with every model call) | 5,485 |
| Per-turn context (open orders, profile, locations, progress, language stamp) | a few hundred |
| History | up to 8,000 chars (about 2,000 tokens) |
| Pre-search tool result | about 300-1,500 |

**Fixed overhead about 11,930 tokens before the customer's words.** Recorded earlier: average input about 8,500 tokens per model call, tool-call rate 18-48 percent of calls, model call median 2.7-3.5 s. Owner assistant: prompt 2,668 tokens + 7,939 tokens of tool schemas.

## 5. Tools
### Customer agent: 32 tools (`make_tools`, rebuilt per message; pydantic schemas cached by `_cached_schema`)
| Tool | Arguments | What it does (first sentence of its docstring) |
|---|---|---|
| `flowers_lookup` | `query?:string, category?:string, color?:string, max_price?:number, currency?:string, sort?:string, min_price?:number, limit?:integer, offset?:integer` | Search the shop catalog. |
| `look_at_photo` | `photo_number:integer` | Analyse an attached customer photo (local matcher first, then vision). |
| `save_gift_feedback` | `order_id:integer, feedback:string` | The person who RECEIVED a gift from us (see 'THIS PERSON RECEIVED A GIFT FROM US') said what they thought about it: save their words with the order and tell the team. |
| `update_order` | `sender_name?:string, sender_phone?:string, recipient_name?:string, recipient_phone?:string, address?:string, delivery_date?:string, delivery_type?:string, delivery_time?:string, note?:string, pickup?:boolean, recipient_is_sender?:boolean, recipient_unknown?:boolean, recipient_phone_is_sender?:boolean` | Save what the customer wrote in the delivery form, and their delivery choice, into their OPEN order. |
| `confirm_item_list` | `-` | Call ONLY when the customer clearly confirmed the list of items in their open order ("yes that's all", "that's everything", "confirm", "no, that's it") after you showed it. |
| `order_details` | `order_id?:integer` | The customer's OWN order, exactly as stored: every item with unit price and line total, subtotal, delivery (type, area, time, fee), service fee / discount, total, amount to pay, paid so far, balance and all form details (sender, recipient, address, date, card note). |
| `my_contacts` | `query?:string` | The customer's saved address book, built by the system from every delivery form they ever filled: each person they sent to, with phone, address, when and how often. |
| `budget_basket` | `budget_tl:number, categories?:array, max_items?:integer` | For "as many items as possible for X TL" / "something for X TL": picks DIFFERENT in-stock catalog items (one of each, cheapest first, spread across categories) whose exact total is as close to the budget as possible without going over, calculated by code. |
| `basket_edit` | `remove?:array, add?:array` | Change the customer's DRAFT selection (the list budget_basket made): remove = names or ids to take out ("yucca marginata"), add = names or ids to put in ("araucaria"). |
| `apply_basket` | `-` | The customer confirmed the draft selection (with the swaps): put EXACTLY that selection on their order, built by code. |
| `swap_item` | `old_item:string, new_item:string, quantity?:integer` | Swap ONE item of the customer's existing order for another ("change the yucca to an araucaria", "instead of the teddy I want the chocolate"): old_item and new_item are names or ids; quantity 0 = keep the old item's quantity. |
| `withdraw_request` | `-` | The customer takes back what they asked for a moment ago: a cancellation or a change of an order ("no wait, keep it", "never mind", "forget the change"). |
| `chat_products` | `query?:string` | The catalog products that were MENTIONED in this chat (by you or the customer), newest first, with id, price and link. |
| `send_order_form` | `sender_name?:string, sender_phone?:string, recipient_name?:string, recipient_phone?:string, address?:string, delivery_date?:string, note?:string` | Send the customer the shop's delivery form to copy, paste and fill, with EVERYTHING WE ALREADY KNOW filled in. |
| `delivery_info` | `place?:string` | The shop's delivery price list. |
| `payment_sent` | `message?:string` | Call when the customer says in TEXT that they have paid, or pastes the text of a transfer (reference / transaction number, amount, sender, date). |
| `change_my_order` | `items:array, remove_custom?:boolean` | Change the catalog items of the customer's OPEN (not yet confirmed) order when they change their mind ("only the first one", "remove the chocolate", "make it 2"). |
| `request_change` | `order_id?:integer, cancel?:boolean, items?:array, address?:string, delivery_date?:string, delivery_type?:string, delivery_time?:string, recipient_name?:string, recipient_phone?:string, note?:string, reason?:string` | The customer wants to CANCEL or CHANGE an order that is waiting for payment or already paid. |
| `convert_currency` | `amount_tl:number, currencies?:array` | Convert an amount in Turkish Lira (a price, a total, an accepted quote) into other currencies with the LIVE rate, calculated by code. |
| `price_total` | `items:array` | Exact total of catalog items, calculated by code: items = [{"product_id","quantity"}]. |
| `catalog_overview` | `-` | What the shop sells: number of products per category and the colors available (no prices: use flowers_lookup, which reads each price live from the shop's page). |
| `count_products` | `query?:string, category?:string, color?:string, max_price?:number, min_price?:number` | Exact number of catalog products matching the filters (prices in TL). |
| `product_details` | `product_id:string` | Full details of one product by id (description, aliases, price, link). |
| `query_knowledge` | `code:string, price_categories?:array` | Run short Python on the catalog for questions the other tools cannot answer (averages, groupings, comparisons, combinations within a budget...). |
| `send_photos` | `items:array, real?:boolean` | Send catalog photos to the customer when they ask to see products. |
| `card_payment_links` | `product_ids?:array, query?:string` | The customer asks to pay by card IN THIS MESSAGE. |
| `business_info_lookup` | `-` | Shop contact, company info, address, Google Maps link, delivery info and opening hours. |
| `flag_admin` | `kind:string, summary:string` | Tell the team about something: kind = custom (custom/not-in-catalog order), unknown (question you cannot answer), issue (complaint, payment screenshot, anything odd). |
| `request_quote` | `other_items:string, catalog_items?:array, notes?:string, confirm_custom?:boolean, sender_name?:string, recipient_name?:string, recipient_phone?:string, address?:string, delivery_date?:string` | Ask the team to price what the catalog does NOT price exactly (a quantity not listed, custom bouquet, special request, or a price question that needs the team). |
| `confirm_quote` | `order_id?:integer` | Call when the customer clearly accepts (yes / ok / confirm) the price the team sent for their order. |
| `off_topic` | `summary:string, severe?:boolean` | Call for disrespect (rude, insulting, swearing, harassing), spam or trolling, or a customer who keeps sending unrelated messages after you already told them this is a flower shop. |
| `place_order` | `items:array, notes?:string, sender_name?:string, recipient_name?:string, recipient_phone?:string, address?:string, delivery_date?:string` | Create an order from catalog items: items = [{"product_id": "...", "quantity": 1, "color": "optional"}]. |

### Owner assistant: 63 tools (`admin_tools`)
| Tool | Arguments | What it does (first sentence of its docstring) |
|---|---|---|
| `flowers_lookup` | `query?:string, category?:string, color?:string, max_price?:number, currency?:string, sort?:string, min_price?:number, limit?:integer, offset?:integer` | Search the shop catalog. |
| `delivery_info` | `place?:string` | The shop's delivery price list. |
| `convert_currency` | `amount_tl:number, currencies?:array` | Convert an amount in Turkish Lira (a price, a total, an accepted quote) into other currencies with the LIVE rate, calculated by code. |
| `catalog_overview` | `-` | What the shop sells: number of products per category and the colors available (no prices: use flowers_lookup, which reads each price live from the shop's page). |
| `count_products` | `query?:string, category?:string, color?:string, max_price?:number, min_price?:number` | Exact number of catalog products matching the filters (prices in TL). |
| `product_details` | `product_id:string` | Full details of one product by id (description, aliases, price, link). |
| `query_knowledge` | `code:string, price_categories?:array` | Run short Python on the catalog for questions the other tools cannot answer (averages, groupings, comparisons, combinations within a budget...). |
| `business_info_lookup` | `-` | Shop contact, company info, address, Google Maps link, delivery info and opening hours. |
| `shipping_plan` | `date?:string` | The delivery plan of a day: "which orders will we ship today / tomorrow / on <date>?". |
| `late_orders` | `-` | The orders that are LATE: paid (confirmed) but not marked as shipped one hour after their delivery date and time. |
| `orders_report` | `period?:string, date?:string, start?:string, end?:string` | The owner asks about orders ("any orders?", "orders today / yesterday / this week / this month / on 3 October / in September", "how many orders"). |
| `decide_order` | `order_id:integer, confirm:boolean, reason?:string, go_ahead_anyway?:boolean, amount_to_pay?:number` | FIRST confirmation (confirm=true): needs the delivery form complete; the customer then gets the price breakdown (items, delivery, total) and the bank details automatically. |
| `confirm_payment_received` | `order_id:integer` | FINAL confirmation: the owner checked the receipt / his account and the payment is in. |
| `reject_payment_proof` | `order_id:integer, reason?:string` | The receipt is not valid or the money has not arrived: the order goes back to waiting for payment (also when it was already marked paid / confirmed by mistake: that confirmation is undone) and the customer is asked for a valid receipt. |
| `approve_order_change` | `order_id:integer` | The owner APPROVES a customer's request to change or cancel an already confirmed (or waiting for payment) order: it is written into orders.csv now (cancel -> status cancelled; changed items / details -> lines, delivery fee and amounts recomputed; if it costs more the customer is asked to pay only the difference). |
| `reject_order_change` | `order_id:integer, reason?:string` | The owner REFUSES the customer's change / cancel request: the order stays exactly as it was and the customer is told. |
| `set_delivery_fee` | `order_id:integer, amount:number` | Set the delivery fee (TL) of an unconfirmed order, e.g. |
| `set_order_total` | `order_id:integer, amount:number, go_ahead_anyway?:boolean` | Set the TOTAL (TL) of an order that has a custom part waiting for a price (the catalog items keep their page prices, so the custom part costs total minus subtotal) and send it to the customer. |
| `recent_orders` | `limit?:integer` | The latest orders as '#number - what the order is' and NOTHING else. |
| `remove_order` | `order_id:integer, confirmed?:boolean` | Delete one order (any status) from the orders file; a backup is taken first. |
| `edit_order_field` | `order_id:integer, field:string, value:string` | Edit one non-money field of an order: address, delivery_date, notes, customer_name, or status (pending, quote, quoted, confirmed, rejected, cancelled; use pending to unconfirm). |
| `check_order_math` | `-` | Audit every order in the file: subtotal equals the sum of its lines, an untouched catalog order's total equals its subtotal. |
| `stop_agent` | `confirm?:boolean` | Stop the agent from working: it stops answering ALL customers. |
| `resume_agent` | `-` | Start the agent working again after it was stopped. |
| `message_customer` | `message:string, customer_number?:string` | Send a message to a customer as the shop. |
| `ask_customer` | `order_id:integer, field:string, message:string` | Ask the customer for ONE specific detail of an open order (e.g. |
| `mute_customer` | `customer_number:string, mute:boolean` | Mute (the agent stops answering this customer) or unmute a customer. |
| `send_orders_file` | `only_today?:boolean` | Send the owner the orders as a CSV file (all, or only today's). |
| `send_stats_file` | `period?:string` | Send the owner the customer/orders statistics sheet for day, week or month. |
| `update_products` | `-` | The owner says the shop's products changed ("we updated our products", new items, removed items). |
| `stop_product_update` | `-` | The owner says to STOP the running product update ("stop the update", "cancel the refresh"). |
| `unblock_customer` | `number:string` | The owner lets a customer write again after the rate limit stopped them for sending messages too fast ("unblock +90533..." / "let her write again"). |
| `create_order_for_person` | `person_name:string, person_phone?:string, same_as?:string, items?:array, recipient_name?:string, recipient_phone?:string, address?:string, delivery_date?:string, delivery_type?:string, note?:string, ordered_via?:string, paid?:string, expect_message?:string` | The owner says someone ORDERED IN PERSON / by phone / outside the chat ("Khaled ordered the same as Yusif, he sends it to his girlfriend Samera, he stays in Famagusta 504, +905550008001"): create the order for him. |
| `link_person_to_number` | `order_id:integer, phone:string` | An in-person customer (an order made by the owner for someone without a number) gave his number: all his orders now belong to that number, so he is on track when he writes to the bot. |
| `sales_report` | `period?:string` | The owner asks for a report: period = day (the night "Z-report": what was done today) / week / month. |
| `mark_order_shipped` | `order_id:integer` | The owner says an order is OUT FOR DELIVERY / shipped / sent / on its way (only after its payment was confirmed and the invoice sent): the order moves to the history and the customer is told it is out for delivery. |
| `add_custom_item` | `name?:string, price?:number, category?:string, description?:string, colors?:string, link?:string, use_last_photo?:boolean` | Add an item the shop sells that is not on the websites. |
| `update_item` | `item?:string, field?:string, value?:string, product_id?:string` | Change ONE catalog item, found by its name or link (nothing is re-scraped). |
| `refresh_item` | `item?:string, product_id?:string, discard_my_edits?:boolean` | Re-read ONE scraped item from its own web page (name, description, photos) after the shop changed it on the website, found by name or link. |
| `customer_profile` | `number?:string, order_id?:integer, name?:string, relationship?:string, note?:string, company?:string, location?:string, character?:string` | The owner's customer notebook. |
| `change_product` | `product_id:string, field:string, value:string` | Change a catalog item (shown to customers at once): field = name, description, colors, available (no hides it), price or category. |
| `reset_products` | `product_id?:string` | Undo the owner's edits (name, price, details...) back to the website defaults for one product id, or all. |
| `remove_item` | `item?:string, product_id?:string, confirm?:boolean` | Remove a catalog item for good, found by name or link: customers no longer see it and NO re-scrape ever adds it back (restore_item undoes it). |
| `restore_item` | `item?:string, product_id?:string` | Bring back an item removed with remove_item, found by its name or product_id (call removed_items to list them). |
| `removed_items` | `-` | The items the owner removed for good (id / name / link), so one can be brought back with restore_item. |
| `exchange_rate` | `currency:string, rate?:string` | Show the live TL rate of a currency (rate empty), set the owner's own rate for 24 h (TL per 1 unit), or rate='auto' to go back to live. |
| `shop_note` | `text_?:string, clear?:boolean` | Add (or clear) a standing instruction that every customer chat follows, e.g. |
| `auto_confirm` | `on?:boolean` | Show (on empty) or set whether complete, fully catalog-priced orders are confirmed automatically. |
| `edit_orders_with_python` | `code:string` | Change the orders with short Python. |
| `undo_last_orders_edit` | `-` | Restore orders.csv from the backup taken before the last python edit. |
| `list_orders` | `limit?:integer, status?:string` | The latest orders regardless of date (newest last), optionally one status. |
| `order_info` | `order_id:integer` | One order exactly as stored: items, quantities, subtotal (catalog part, calculated), total (set price), status, address, date, notes. |
| `find_orders` | `query?:string, status?:string, since?:string, limit?:integer` | Search ALL orders ever made (they are kept permanently), newest first. |
| `find_customers` | `query?:string, limit?:integer` | Search ALL customers ever seen (kept permanently): by name, number, relationship or notes. |
| `chat_history` | `number:string, limit?:integer` | The latest messages of a customer chat (default 12, up to 100). |
| `search_chats` | `query:string, number?:string, limit?:integer` | Search the words in EVERY stored customer chat (all words must appear), newest first; number = limit it to one customer. |
| `find_products` | `query:string` | Find catalog items by name: id, name, current price, sale price, and which fields the owner has overridden. |
| `switch_order` | `order_id:integer` | Make this order the current one, when the owner moves to another order. |
| `order_ready` | `order_id:integer, ready?:boolean` | The owner says an order is READY (made, waiting for delivery). |
| `send_photo_to_customer` | `order_id:integer, caption?:string` | Send the photo the owner sent last (within the hour) to the customer of this order, e.g. |
| `confirm_all_ready` | `-` | The owner says "confirm all" / "approve everything": give the FIRST confirmation to every order that is waiting for it and ready (priced, delivery form complete, fee known). |
| `decline_all_waiting` | `reason?:string` | The owner says "decline / reject all (of them)": reject every order that is still waiting for the first confirmation (pending, quote, quoted); each customer is told and offered alternatives. |
| `answer_missed` | `yes:boolean` | After resume_agent listed customers who wrote while the agent was off: yes = the agent answers every one of them now (as normal messages); no = their kept messages are dropped and nobody is answered. |

Read-only fast-model subset: `business_info_lookup`, `catalog_overview`, `convert_currency`, `count_products`, `delivery_info`, `flowers_lookup`, `price_total`, `product_details`, `query_knowledge`, `send_photos`.

## 6. Business logic
**Statuses** (`core.py`): `pending` → `quote`/`quoted` (custom item awaiting the owner's price) → `awaiting_payment` → `payment_review` (receipt in) → `confirmed` (paid, final) → `completed` (shipped); `rejected`/`cancelled` = Lost. `OPEN=(pending,quote,quoted)`, `LOCKED=(awaiting_payment,payment_review,confirmed,completed)`.

**Flow (code + prompt):** items → form → delivery choice → customer confirms the whole order incl. delivery fee and total (`confirm_item_list`; signature covers items and delivery details) → owner confirms (`decide_order`) → quotation PDF + bank details (code-written; the LLM words only two lines) → receipt → automatic check (`receipt.py`: amount, receiving IBAN, date, own-document detection) → owner confirms payment (`owner_says_ok`: explicit yes required; complaints never confirm).

**Edits / cancellations:** before final payment confirmation an edit applies at once and re-quotes (`change_apply(requote=True)`, status back to `pending`) and a cancel just cancels (undo within 30 min); after payment the owner decides (`change_request` stored; approval sends a new quotation with a code-written "why the total changed"; an approved cancel books a loss and deducts the sale).

**Prices:** `prices.json` merged into the graph, refreshed nightly 02:00-05:00 and on demand; the model may only state amounts that appear in a tool result.
**Delivery:** `data/delivery.json` areas (minimum, departure, jet fee); one shipment = one fee; owner note when the time is outside 08:00-23:00.
**Identity:** ids are WhatsApp numbers or `tg:<id>`; `core.link()` joins ids that share any identifier (user tag, phone given in a form); `core.contacts()` is the address book derived from orders.
**Owner side:** alert cards, "latest alert" focus rule, late-order alert (paid, 1 h after delivery time), morning report (on-going + today's shipments), Z-report 23:00, progressive week/month PDFs, lead alert, payment undo, shipping plan, orders report.

## 7. Performance findings (evidence)
*Measured on this machine:*
| Item | Result |
|---|---|
| `make_tools()` first / repeat | 38 ms / 0.8 ms (schema cache works) |
| `find_flowers` (260 products, in memory) | 1.1 ms per call |
| `core.orders()` (whole CSV parsed per call) | 0 rows 0.03 ms · 200 rows 0.87 ms · 2,000 rows 11.96 ms · 10,000 rows 49.62 ms (file 1.4 MB) |
| `kget` / `kset` (SQLite) | 0.10 ms / 0.13 ms per call |

**Ranked findings**
1. **LLM latency dominates.** Model call median 2.7-3.5 s plus the fixed 3 s debounce gave a *recorded* customer-visible median about 5.1 s and p90 about 8.3 s (10 scripted customers, gpt-5.6-luna, reasoning none). Tool turns need 2-3 sequential model calls.
2. **Large fixed prompt:** about 11,930 tokens of prompt + tool schemas per call; the provider cache makes it cheap, and volatile context follows the fixed part by design. The prompt is one dense 56-line block with overlapping rules; one conflict: the Telegram context line always tells the model to ask for the phone, while `sender_known()` already knows it for returning customers.
3. **`orders.csv` is re-parsed on almost every helper call** (`core.orders()` is called throughout: `open_order`, `last_form`, `contacts`, alerts, guards). Under 1 ms at 200 orders, linear later (about 50 ms per call at 10,000), and every write rewrites the whole file under one in-process lock.
4. **Single process, shared files** (SQLite, CSV, JSON written by the web process and background threads; the sandbox is a second process): fine for one shop, not horizontally scalable.
5. **Worker threads** (`asyncio.to_thread(_batch)`): fine for the tested 10 customers; the 50-concurrent target depends on thread pool size and OpenAI rate limits (not load-tested here).
6. A reply failing `ungrounded` triggers one extra full model call.

## 8. Risks and gaps
* Some behaviour still depends on prompt compliance (the item-list confirmation, "never flag_admin" rules); the project's answer has been functional guards (`owner_says_ok`, routing inside `decide_order`, `guard()`, `cancel_now`, `ungrounded_why`).
* Chat history is stored forever; only the last 8,000 chars reach the model.
* WhatsApp username / hidden-number fields are read best-effort; the real webhook shape is unverified.
* Delivery hours conflict in the data (website 09:00-21:00 vs override 08:00-23:00).
* No load test, no live metrics store; latency figures come from scripted runs. No git history; backups are dated file copies.

## 9. Tests
`tests/test_core.py`: 281 tests with a fake chat model (no network), temp state folder, blank channel tokens. Live-model checks were ad-hoc harness scripts (not in the repo).

Archived shop-specific prompts have been removed. See `agent.py` and `data/persona.md` for the current demo prompts.
