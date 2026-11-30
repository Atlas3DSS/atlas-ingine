#!/usr/bin/env python3
"""Draw figures/architecture.svg and .png for the Atlas Omni Wallet design (see ../ARCHITECTURE.md)."""
import glob
import os
import pathlib
import subprocess
from xml.sax.saxutils import escape

HERE = pathlib.Path(__file__).resolve().parent
W, H = 2400, 1250
INK, GREY, LINE, FILL = "#1a1f26", "#5b6470", "#b9c1ca", "#f4f6f8"
LBL, LBLFILL = "#8a6d1f", "#fbf4e2"
out = []


def rect(x, y, w, h, fill=FILL, stroke=LINE, sw=2, dash=None, rx=10):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')


def text(x, y, s, size=20, weight=400, fill=INK, anchor="start", italic=False, family="DejaVu Sans"):
    st = ' font-style="italic"' if italic else ""
    out.append(f'<text x="{x}" y="{y}" font-family="{family}, sans-serif" font-size="{size}" font-weight="{weight}" '
               f'fill="{fill}" text-anchor="{anchor}"{st}>{escape(s)}</text>')


def lines(x, y, rows, size=20, lh=None, **kw):
    lh = lh or round(size * 1.35)
    for i, s in enumerate(rows):
        text(x, y + i * lh, s, size=size, **kw)


def path(points, stroke=INK, sw=3, dash=None, arrow=True):
    d = "M " + " L ".join(f"{x} {y}" for x, y in points)
    da = f' stroke-dasharray="{dash}"' if dash else ""
    mk = f' marker-end="url(#arr{"L" if stroke == LBL else ""})"' if arrow else ""
    out.append(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{sw}"{da}{mk}/>')


TOP, BOT = 250, 760  # main band
cols = {"A": (40, 200), "B": (290, 210), "C": (550, 350), "D": (940, 350), "E": (1340, 270), "F": (1660, 280),
        "G": (1990, 190), "H": (2220, 140)}

text(40, 60, "Atlas Omni Wallet: one path from request to chain", size=36, weight=700)
text(40, 100, "Design. Nothing here is built. Solid arrows carry the transaction bytes and what is derived from them; "
              "the dashed line carries the requester's own description.", size=21, fill=GREY)

heads = {"A": ["Request"], "B": ["1  Intake"], "C": ["2  Chain adapter", "read-only before signing"],
         "D": ["3  Independent decoder", "never receives the label"], "E": ["Unified Intent", "Record"],
         "F": ["4  Gate", "Verified Ledger, no model"], "G": ["5  Signer"], "H": ["Chain"]}
for k, (x, w) in cols.items():
    hs = heads[k]
    if k == "E":
        text(x, TOP - 50, hs[0], size=24, weight=700)
        text(x, TOP - 20, hs[1], size=24, weight=700)
    else:
        text(x, TOP - 50 if len(hs) > 1 else TOP - 20, hs[0], size=24, weight=700)
        if len(hs) > 1:
            text(x, TOP - 20, hs[1], size=19, fill=GREY)
    if k not in ("C", "D"):
        rect(x, TOP, w, BOT - TOP)

# A request
x, w = cols["A"]
lines(x + 14, TOP + 44, ["A website,", "another app,", "an agent, or", "the input bar", "asks for a", "signature."], size=20)
# B intake
x, w = cols["B"]
lines(x + 14, TOP + 44, ["Splits the", "request in two:"], size=20)
rect(x + 14, TOP + 120, w - 28, 74, fill="#ffffff")
lines(x + 26, TOP + 150, ["raw bytes", "of the transaction"], size=18)
rect(x + 14, TOP + 330, w - 28, 126, fill=LBLFILL, stroke=LBL, dash="8 6")
lines(x + 26, TOP + 362, ["label:", "whatever the", "requester says", "it does"], size=18, fill="#5c4812", italic=True, family="Liberation Serif")
path([(cols["A"][0] + cols["A"][1], TOP + 157), (x - 4, TOP + 157)])
# lanes
lanes = [("Ethereum and EVM L2s", "interface, proxy implementation", "calls, call type, approvals"),
         ("Bitcoin (UTXO)", "previous outputs", "inputs, outputs, sighash flags"),
         ("Solana", "address lookup tables", "instructions, authorities"),
         ("Cosmos chains", "message types", "messages, grants"),
         ("Sui", "objects, package ids", "commands, object owners")]
cx, cw = cols["C"]
dx, dw = cols["D"]
ex, ew = cols["E"]
lane_h, gap = 90, 15
for i, (name, fetch, dec) in enumerate(lanes):
    y = TOP + i * (lane_h + gap)
    rect(cx, y, cw, lane_h)
    text(cx + 14, y + 36, name, size=21, weight=700)
    text(cx + 14, y + 68, fetch, size=18, fill=GREY)
    rect(dx, y, dw, lane_h)
    text(dx + 14, y + 36, name.split(" (")[0].replace("Ethereum and EVM L2s", "EVM").replace("Cosmos chains", "Cosmos") + " decoder", size=21, weight=700)
    text(dx + 14, y + 68, dec, size=18, fill=GREY)
    path([(cx + cw, y + lane_h / 2), (dx - 4, y + lane_h / 2)], sw=2.5)
    path([(dx + dw, y + lane_h / 2), (dx + dw + 22, y + lane_h / 2), (dx + dw + 22, TOP + 255), (ex - 4, TOP + 255)],
         sw=2.5, arrow=(i == 2))
# bytes from intake to adapter lanes
bx, bw = cols["B"]
path([(bx + bw - 14, TOP + 157), (cx - 24, TOP + 157)], arrow=False)
for i in range(5):
    y = TOP + i * (lane_h + gap) + lane_h / 2
    path([(cx - 24, TOP + 157), (cx - 24, y), (cx - 4, y)], sw=2.5)
text(cx, BOT + 30, "Reads only what decoding needs.", size=18, fill=GREY)
text(dx, BOT + 30, "Vault: two separate decoders must agree.", size=18, fill=GREY)
# E record
lines(ex + 14, TOP + 44, ["chain, account", "actions[ ]", "control_changes[ ]", "fee, validity", "digest", "coverage"], size=21, lh=44,
      family="DejaVu Sans Mono")
lines(ex + 14, TOP + 330, ["One shape for", "every chain.", "", "Anything the", "decoder cannot", "explain: BLOCK."], size=19, fill=GREY)
# F gate
fx, fw = cols["F"]
lines(fx + 14, TOP + 44, ["Fixed rules:"], size=20, weight=700)
lines(fx + 14, TOP + 84, ["allowlist", "velocity cap", "time-lock", "control-change refusal", "decode-complete", "counter-fresh"], size=20, lh=36)
text(fx + 14, TOP + 340, "PASS", size=22, weight=700, fill="#1a7f4b")
text(fx + 92, TOP + 340, "HOLD", size=22, weight=700, fill="#9a6700")
text(fx + 172, TOP + 340, "BLOCK", size=22, weight=700, fill="#c0392b")
lines(fx + 14, TOP + 380, ["plus a hash-chained", "receipt for every", "decision"], size=19, fill=GREY)
path([(ex + ew, TOP + 255), (fx - 4, TOP + 255)])
# G signer
gx, gw = cols["G"]
rect(gx + 12, TOP + 20, gw - 24, 190, fill="#ffffff")
lines(gx + 24, TOP + 54, ["Phone"], size=21, weight=700)
lines(gx + 24, TOP + 86, ["SLH-DSA +", "ECDSA hybrid,", "stateless"], size=18, fill=GREY)
rect(gx + 12, TOP + 230, gw - 24, 190, fill="#ffffff")
lines(gx + 24, TOP + 264, ["Vault"], size=21, weight=700)
lines(gx + 24, TOP + 296, ["LMS key made", "and used in", "a hardware", "module"], size=18, fill=GREY)
lines(gx + 14, TOP + 456, ["Signs only", "on PASS."], size=19, fill=GREY)
path([(fx + fw, TOP + 255), (gx - 4, TOP + 255)])
# H chain
hx, hw = cols["H"]
lines(hx + 12, TOP + 44, ["Broadcast", "through the", "adapter."], size=19)
path([(gx + gw, TOP + 255), (hx - 4, TOP + 255)])

# signing view panel
PY, PH = 880, 330
rect(290, PY, 1320, PH, fill="#ffffff", stroke=INK, sw=2.5)
text(430, PY + 40, "Signing view: what the person sees", size=24, weight=700)
rect(310, PY + 64, 380, 240, fill=LBLFILL, stroke=LBL, dash="8 6")
lines(328, PY + 104, ["What the request says"], size=21, weight=700, fill="#5c4812")
lines(328, PY + 140, ["The label, shown in a fenced", "column as unverified text.", "It goes nowhere else."], size=19, fill="#5c4812")
rect(720, PY + 64, 440, 240)
lines(738, PY + 104, ["What the bytes do"], size=21, weight=700)
lines(738, PY + 140, ["Written from the record:", "action, target, value, call type,", "control changes, digest to sign."], size=19, fill=GREY)
rect(1190, PY + 64, 400, 240)
lines(1208, PY + 104, ["Verdict and gates"], size=21, weight=700)
lines(1208, PY + 140, ["PASS, HOLD or BLOCK from", "the gate, with the rule that", "fired and the receipt."], size=19, fill=GREY)
# label path (dashed) from intake label box down to fenced column
path([(bx + bw / 2, TOP + 456), (bx + bw / 2, PY + 60)], stroke=LBL, sw=3, dash="10 7")
text(bx + bw / 2 + 16, BOT + 60, "label only", size=19, fill=LBL, italic=True, family="Liberation Serif")
# record to "what the bytes do"
path([(ex + ew / 2, BOT), (ex + ew / 2, BOT + 70), (940, BOT + 70), (940, PY + 60)])
text(960, BOT + 94, "record", size=19, fill=GREY)
# gate to verdict
path([(fx + fw / 2, BOT), (fx + fw / 2, BOT + 100), (1390, BOT + 100), (1390, PY + 60)])
text(1620, BOT + 92, "verdict", size=19, fill=GREY)

# tiers panel
TX, TW = 1660, 700
rect(TX, PY, TW, PH, fill="#ffffff", stroke=INK, sw=2.5)
text(TX + 20, PY + 40, "At the chain: who enforces each rule", size=24, weight=700)
tiers = [("1  Native", "The chain's own consensus rules."),
         ("2  Smart account", "A contract or program on the chain."),
         ("3  Off-chain co-signing", "Only our gate, in front of a key in the chain's")]
ty = PY + 58
for i, (name, who) in enumerate(tiers):
    hh = 70 if i < 2 else 96
    rect(TX + 20, ty, TW - 40, hh)
    text(TX + 36, ty + 30, name, size=21, weight=700)
    text(TX + 36, ty + 57, who, size=19, fill=GREY)
    if i == 2:
        text(TX + 36, ty + 83, "native scheme. No on-chain protection if that scheme breaks.", size=19, fill=GREY)
    ty += hh + 8
path([(hx + hw / 2, BOT), (hx + hw / 2, PY - 4)])

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
       '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
       f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{INK}"/></marker>'
       '<marker id="arrL" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
       f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{LBL}"/></marker></defs>'
       f'<rect width="{W}" height="{H}" fill="#ffffff"/>' + "".join(out) + "</svg>")
(HERE / "architecture.svg").write_text(svg, encoding="utf-8")
wrap = HERE / "_architecture_wrap.html"
wrap.write_text(f'<!doctype html><html><body style="margin:0;background:#fff">{svg}</body></html>', encoding="utf-8")
chrome = sorted(glob.glob(os.path.expanduser(
    "~/.cache/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell")))[-1]
subprocess.run([chrome, "--no-sandbox", "--hide-scrollbars", "--force-device-scale-factor=1", f"--window-size={W},{H}",
                f"--screenshot={HERE / 'architecture.png'}", f"file://{wrap}"], check=True, capture_output=True)
wrap.unlink()
print("architecture.png", (HERE / "architecture.png").stat().st_size)
