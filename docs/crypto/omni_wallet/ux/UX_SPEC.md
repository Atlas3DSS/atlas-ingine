# Atlas Omni Wallet: Zero Chrome UX specification (design, v0.2, 2026-11-29)

Status: design only. No transaction decoder, chain adapter, signer or price feed exists yet. Every screen in `screens/` is a
mockup with sample data. Facts about chains are in `CAPABILITY_MATRIX.md` with their sources; test results will come
from the N1 to N4 runs and are not assumed here.

## The idea in one picture

A transaction arrives like a sealed box with a label on it. The label is whatever the requesting website, app or
agent says the transaction does. The wallet ignores the label, X-rays the box (decodes the raw bytes itself) and
shows the X-ray. In the Bybit theft the label said "routine transfer" and the box held "hand control of the vault
to someone else". This wallet's signing screen is the X-ray with the label beside it, and the host refuses the
box when its rules say so.

## Rules the design follows

1. **Nothing at rest.** The resting screen is the input bar (text and microphone) on an empty field. Balances,
   history and settings appear only when asked for and leave when dismissed. This is Default Mode. Power Mode
   (its own section below) is opt-in and never the starting screen.
2. **The bytes are the only source for the signing view.** The view is built from the raw transaction by a decoder
   that receives no text, names, icons or amounts from the requester. Requester text is shown in one fenced column
   labelled "what the request says", in a different typeface, length-capped, and never inside the verdict.
3. **The host decides.** PASS, HOLD or BLOCK comes from fixed rules checked outside any model. A BLOCK cannot be
   overridden from the signing screen. Changing a rule is its own time-locked, recorded action.
4. **No blind signing.** If the bytes cannot be fully decoded, the verdict is BLOCK ("cannot decode").
5. **Enter never signs.** To sign, the user types the amount shown in the X-ray (or, when no funds move, the action
   word in the headline) and then Enter. This is a proposal and needs a usability test.
6. **A model may explain, never decide.** Any model-written summary sits below the decoded facts, labelled, and
   cannot change the verdict. A learned anomaly detector may add a freeze; it can never approve or unfreeze.
7. **Every line has a source.** Decoder version hash, raw-bytes hash and the digest to be signed are on screen.
   For a hardware signer the same digest must appear on the device.

## States

| State | What is on screen | Leaves by |
|---|---|---|
| Rest | Input bar only | typing, speaking, or an incoming request |
| Asked | The answer to a typed question (balance, history, a rule), full width, above the bar | Esc |
| Decoding | Raw bytes hash and "decoding"; nothing can be signed | decoder result |
| Verdict PASS | Verification view, green strip | typed approval, `reject`, Esc |
| Verdict HOLD | Verification view, amber strip with the time-lock countdown | `cancel`, or the delay ending (then PASS) |
| Verdict BLOCK | Verification view, red strip with the rules that fired | Esc; `why <rule>` explains |
| Signing | Digest to match on the signer; custody step shown | signer result |
| Receipt | Ledger receipt, chain transaction id when broadcast | Esc |

## Verification view (one screen, top to bottom)

1. **Verdict strip.** PASS / HOLD / BLOCK and one sentence written from the decoded bytes: what moves, to whom,
   and whether control changes. Example PASS: "Sends 12.5 ETH to Treasury-Cold-2 (on your list since 2026-10-02)."
   Example BLOCK: "Changes who controls this Safe. No funds move now."
2. **Label against X-ray.** Two columns, row by row: action, target, value, function, call type, control changes,
   chain, nonce, fee. Left: what the request says (fenced, at most 24 characters per row; the full text is under
   `diff`). Right: what the bytes do. A row that differs is marked and moved to the top. A row the request does
   not mention says "(none stated)". The target cell reads `address = your label`.
3. **Decoded call tree.** Each call on its own line: full target address in groups of four, the user's own label
   for it if listed, function name from the wallet's local registry (never from the request), arguments, value.
   Nested calls are indented. Flags sit at the line they belong to: DELEGATECALL, CONTROL CHANGE, UNLIMITED
   APPROVAL, UNKNOWN FUNCTION, UNLISTED TARGET, LOOKALIKE ADDRESS.
4. **Gates.** Four rows (five for a vault account), each PASS / HOLD / BLOCK with its number. A gate that is
   not reached because an earlier one blocked shows "n/a":
   - Allowlist: target listed or not, and since when.
   - Velocity: spent this window against the cap, as a bar. The cap is per asset and counts token amounts
     decoded from call data as well as native value. An asset the local registry cannot identify is treated as
     over the cap: BLOCK on a vault account, HOLD on a phone account.
   - Time-lock: delay required, earliest time it can execute.
   - Control changes: none, or the list. The forms on each chain are in `ARCHITECTURE.md` (for example module
     enable, proxy upgrade, permit signatures, authority changes, address aliases). On a vault account any control
     change is a BLOCK at the signing screen and can only be made through the time-locked rule path. On a phone
     account it is a HOLD under the time-lock.
   - Counter (vault accounts only): hardware counter against ledger counter.
5. **Custody.** Which signer will sign and its state:
   - Phone: "SLH-DSA + ECDSA hybrid. Stateless: safe to restore from backup."
   - Vault: "LMS key inside a hardware module. Next leaf 412 of 1,024. Module counter equals ledger counter."
     A mismatch is a BLOCK: "ledger is behind the hardware counter (rollback or clone)".
   - How the chain will check it: native, smart account, or co-signed off-chain (see the capability matrix).
6. **Receipt line.** Verified Ledger receipt id; ledger chain hash, decoder version hash and raw-bytes hash as
   12-character prefixes (`raw` shows them in full); and the digest in full. On PASS it is labelled "digest to
   sign"; on BLOCK it is labelled "digest of these bytes (not signed)" and is not sent to any signer.
7. **Input bar.** The only control.

Simulated effects (for example "storage slot 0 of the Safe would change") are a separate, labelled block under the
call tree. No gate depends on a simulation: the rule that stops a Bybit-shaped transaction is "a delegatecall from
a multisig to a target not on the delegatecall list is refused", which needs only the decoded request. A Safe
owner is asked to sign typed data that carries the call type, so that request is what the wallet decodes; a
request that carries only a hash cannot be decoded and is a BLOCK under rule 4. A batch is itself a delegatecall
to a batch library: the library must be on the delegatecall list and every inner transaction is checked.

## Keys and typed commands

| Input | Does |
|---|---|
| typed amount or action word, then Enter | sign (only on PASS) |
| `reject` or Esc | refuse and record |
| `why` / `why velocity` | plain explanation of the verdict or one rule |
| `raw` | the bytes in hex with field boundaries |
| `diff` | only the rows where label and X-ray differ |
| `cancel` | cancel a transaction waiting on its time-lock |
| Tab / Shift+Tab | move between the view's blocks; arrows scroll the call tree |
| `Ctrl+F10` or `power` | Power Mode (opt-in; section below), as in the other Atlas applications |
| `?` | list of keys |

No action needs a pointer. Nothing signs on a single key press, on a click, or on voice alone.

## What stops interface spoofing (each is a test to write, not a result)

| Spoof | Control in this design |
|---|---|
| Interface shows one transaction, signer gets another | The view is built from the bytes that will be signed; the digest shown is the digest signed and must match the hardware signer's display |
| Friendly name or icon hides a hostile contract | Names come only from the user's own allowlist and local registry; requester names stay in the fenced column |
| Fake token symbol or decimals | Symbol and decimals from a local registry keyed by chain and address; unknown tokens show as their address |
| Lookalike destination (address poisoning) | Full address always shown; an unlisted address similar to a listed one is flagged |
| Unicode tricks, long strings, embedded instructions in request text | Fenced column: plain text, length-capped, confusable characters flagged, never read as instructions |
| Model persuaded by a hostile image or text to call the transaction safe | The verdict comes from host rules; model text cannot enter the verdict strip or the gates |
| Rollback or cloning of the signer's state | The vault key signs inside a hardware module whose own counter prevents reuse; the gate also refuses to send it a request when that counter and the ledger disagree |
| Rule quietly loosened before a theft | Rule changes are time-locked, recorded, and shown on the next signing screen |

## Power Mode (opt-in)

Default Mode is unchanged: nothing at rest, one input bar. Power Mode is a second screen for people who want the
panels of a conventional wallet. `Ctrl+F10` or typing `power` opens it, a "POWER MODE" strip is on screen while it
is open, and `Ctrl+F10` or Esc leaves it. It is off at every start (open question 5).

In one picture: Power Mode is a window, not a door. Its panels can show anything. The only thing that passes from
them to the signing path is a raw transaction through intake, and it is X-rayed there like a request from any
website (`screens/08_power_boundary.png`; process boundary in `ARCHITECTURE.md`).

### Rules Power Mode adds

- **P1. One signing screen.** A request to sign replaces Power Mode with the verification view above, full window:
  the same view Default Mode shows. No panel has a sign, approve or confirm control.
- **P2. Panels are display only.** A panel cannot sign, approve, pre-approve, shorten a time-lock, or change a
  rule, a cap, the allowlist, the local registry or the chain adapter's endpoints.
- **P3. Nothing a panel shows is an input to the gate, in either direction.** A price, an indicator, a quarantine
  mark or a session's history neither loosens nor tightens a verdict. The verdict is a function of the rules and
  the bytes. A request that starts from a quarantined item is blocked by what its bytes do, not by the mark.
- **P4. A panel's request is a requester's request.** A swap, an NFT transfer or a dApp call started from a panel
  produces raw bytes and a label. The label, including any quote, goes to the fenced column.
- **P5. Untrusted content is fenced and marked.** A panel fed by a price feed, a router, a dApp or NFT metadata
  has a dashed border. Its content stays inside the panel: it cannot take the whole window, draw over the verdict
  strip or the input bar, or read what is typed into the bar.
- **P6. Charts are information.** The charting panel carries "Informational only — not financial advice" at all
  times and has no trade control. An alert notifies; it does not prepare or open a transaction (open question 6).
- **P7. Stale data says so.** A feed that stops shows "no data since 14:02 UTC", not its last value as current.

### Panels

| Panel | Shows | Data from | Acting on it |
|---|---|---|---|
| Accounts | Every account on every chain family in the matrix, grouped by custody (phone, vault, hardware wallet); watch-only addresses | chain | Choosing an account changes what the panels show. Adding or removing an account's signer is a control change through the time-locked rule path |
| Portfolio | Amounts per account and asset; fiat estimates | amounts from chain, prices from the feed | Nothing. Spending caps are counted in units of each asset, so no price reaches a cap |
| Swap, route preview | Quoted output, route and hops as the router states them | a router's quote (untrusted) | `swap` builds the transaction. The X-ray reads the minimum received, every spender and any approval from the bytes; the quote is its label |
| dApp sessions | Connected sites, chain, account, requests waiting and blocked | the host's session records | `revoke <name>` ends a session. A session never pre-approves: no session keys, no auto-sign |
| Networks, RPC | Chains, endpoints, health | settings | A custom endpoint for the panels takes effect at once and can mislead only the panels. The chain adapter's endpoints are a rule: changing one is time-locked and recorded |
| Key slots | Signer in each slot: phone hybrid, vault LMS with leaves left, hardware wallet | the host | Read-only here. Adding, removing or rotating a key is a control change |
| NFT gallery | Items per account, with picture and metadata | ownership from chain; metadata and pictures from their own addresses (untrusted) | Transfer, listing and burn are transactions and go to the X-ray. Quarantine below |
| Token tracker, meme tokens included | Watched tokens, price change, holdings | chain and the feed | Tracking a token does not register it. The signing screen shows an unregistered token as its address, whatever nickname the tracker has |
| Charts | Candles and indicators, below | a market data feed (untrusted) | Nothing |
| Rules | Allowlist, caps, delays, delegatecall list, registry, adapter endpoints | the host | Each change is its own time-locked, recorded action (rule 3) |
| Ledger | Receipts and verdict history | Verified Ledger | Read-only |

### Quarantine for items that arrive unasked

An NFT or token that reached an account without the user's own signed action, or whose contract is not in the
local registry, is quarantined. No picture is fetched, no link works, nothing in its metadata runs, and its name is
plain length-capped text. `show <item>` loads the picture inside the panel and the mark stays; `trust <item>`
removes the mark (open question 7). Both change the display only.

Moving, burning or "claiming" such an item is a transaction. A blanket approval reached this way (`approve` of the
maximum amount, `setApprovalForAll`, a Permit or Permit2 signature) gets no special path: the decoder names it
UNLIMITED APPROVAL and a control change, an approval counts against the velocity cap at the amount approved, and
the allowlist applies to the spender (`screens/07_power_block_approve.png`).

### Charting panel

Updates as the feed delivers candles. No feed is wired; the mockup's candles are a seeded random walk.

| Line | Definition used | Default |
|---|---|---|
| Candles | open, high, low, close and volume per interval, from the feed | 15 min |
| SMA | mean of the last n closes | n = 50 |
| EMA | starts at the mean of the first n closes, then weight 2 / (n + 1) on each new close | n = 12 |
| Bollinger Bands | SMA(n) plus and minus k standard deviations (population) of the last n closes | n = 20, k = 2 |
| VWAP | sum of typical price times volume, divided by summed volume, from 00:00 UTC; typical price is (high + low + close) / 3 | one UTC day |
| RSI | Wilder's smoothing of gains and losses | n = 14 |
| MACD | EMA(12) minus EMA(26); signal is EMA(9) of that line; histogram is line minus signal | 12, 26, 9 |
| Volume | volume per interval, coloured by the candle's direction | |

Limits to print beside it: the lines are arithmetic on the feed's candles; the wallet does not verify a feed; the
price of a thinly traded token can be moved on its own venue. The values on the mockup were recomputed with a
second, separately written calculation and agree.

### What Power Mode adds to the spoofing table (tests to write, not results)

| Spoof | Control in this design |
|---|---|
| A panel draws a fake PASS strip or a fake signing screen | P5: untrusted content cannot leave its panel; the real view takes the whole window, and for a hardware signer the digest must match the device |
| A forged chart or feed pushes a trade | P3: no gate reads it. Limit: the rules still allow trades the user chooses |
| An NFT picture or its metadata carries script or instructions | Quarantine; pictures are decoded in the display process, which holds no keys; text is never read as instructions |
| A site asks for a blanket approval "to save clicks" | No session keys or auto-sign; every request is gated; UNLIMITED APPROVAL is flagged from the bytes |
| A custom RPC lies about balances or contract code | Only the panels can be misled; the adapter's endpoints are rules |
| A tracked token's nickname imitates a known token | The signing screen uses the local registry; an unregistered token shows as its address |

### Coverage against existing wallets

The target is the feature set of a Solana wallet such as Phantom and an EVM wallet such as MetaMask, in one place,
plus the other chain families in the matrix. The panel list covers the features named in the owner's directive.
It has not been checked against either product's current documentation, so no parity claim is made yet; that
check, with sources, is owed. Three conventional behaviours are left out on purpose because each would pre-approve
or bypass the X-ray: a blind-signing switch, automatic approval for a connected site, and a trade button on a
chart.

## Mockups

`screens/01_rest.png`, `02_pass_transfer.png`, `03_block_control_change.png`, `04_hold_timelock.png`,
`05_vault_custody.png`, `05b_vault_counter_mismatch.png`, built by `screens/build_screens.py`; Power Mode:
`06_power_mode.png`, `07_power_block_approve.png`, `08_power_boundary.png`, built by
`screens/build_power_mode.py`. Sample data only: the caps, delays, addresses, tokens and prices on them are invented
for the picture. Local page:
http://127.0.0.1:8811/omni_wallet_1226/

## Open questions for the owner

1. Typed approval (rule 5): the amount, the action word, or something else?
2. Should an unlisted destination be BLOCK by default (strict) or HOLD under the time-lock (practical for a
   phone wallet)? The mockups assume BLOCK for the vault and HOLD for the phone.
3. Voice: may voice start a transaction? The design lets voice ask and prepare, never sign.
4. Signature size against cost on Ethereum: an SLH-DSA-128s signature is 7,856 bytes (314,240 calldata gas at the
   live floor price, before any on-chain verification); LMS H10/W8 is 1,452 bytes (58,080). The design keeps LMS
   for the vault and SLH-DSA for the phone; say if the phone should avoid on-chain hash-based signatures on
   Ethereum and use them only for the off-chain approval path.
5. Power Mode: off at every start (assumed), or does it stay on once chosen?
6. Chart alerts: notify only (assumed), or may an alert open a prepared transaction on the X-ray?
7. Quarantine: is `trust <item>` enough to release an item, or should release wait like a rule change?
8. Feed and RPC providers learn which tokens and addresses are watched. Which sources are acceptable, and is a
   local node the default for the vault?
