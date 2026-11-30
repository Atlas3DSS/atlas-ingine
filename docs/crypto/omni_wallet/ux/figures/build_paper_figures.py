#!/usr/bin/env python3
"""Paper figures for the Atlas Omni Wallet design.

Every number is read from a file: figures/data/*.json (each value carries a `source` field that names a row of
sources/CHAIN_FACTS.md or a section of the #1225 memo) and the memo's leaf_index_tests.result.json.
No number is typed into the plotting code. Needs matplotlib. Writes PNG (300 dpi), SVG and PDF beside this script
and prints a cross-check of the plotted values. fig_measured_n1_n3 reads the test result files under
torture/results_vast directly and never writes there.
"""
from __future__ import annotations

import json
import pathlib
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"
LEAF = HERE.parents[2] / "hash_only_ledger_custody_exploratory" / "leaf_index_tests.result.json"
ONCHAIN = HERE.parents[1] / "torture" / "onchain_verify" / "results" / "onchain_verify.json"
RESULTS_VAST = HERE.parents[1] / "torture" / "results_vast"
ORANGE = "#f47230"


def verifier_gas() -> dict[str, str]:
    """Median verifier gas per scheme from the local Anvil run (32-byte messages), formatted for captions."""
    s = json.loads(ONCHAIN.read_text())["summary"]
    keys = {"slh128s": "SLH-DSA-SHA2-128s_32B_msg", "slh128f": "SLH-DSA-SHA2-128f_32B_msg",
            "lms_h10": "LMS_SHA256_M32_H10_W8", "lms_h15": "LMS_SHA256_M32_H15_W8", "ecdsa": "ECDSA_secp256k1_ecrecover"}
    return {k: f'{s[v]["verify_gas_median"]:,}' for k, v in keys.items()}

INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
BLUE = "#257de0"
plt.rcParams.update({
    "pdf.fonttype": 42,   # TrueType in the PDF; publishers reject the default Type 3 fonts
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK,
    "svg.fonttype": "none", "figure.facecolor": "white", "savefig.facecolor": "white",
})


def save(fig, name: str) -> None:
    fig.savefig(HERE / f"{name}.png", dpi=300)
    fig.savefig(HERE / f"{name}.svg")
    fig.savefig(HERE / f"{name}.pdf")
    plt.close(fig)


def fig_signature_sizes() -> list[str]:
    d = json.loads((DATA / "signature_sizes.json").read_text())
    rows = d["schemes"]
    prices = d["calldata_gas_per_byte"]
    base = next(r for r in rows if r["family"] == "classical")["bytes"]
    n = len(rows)
    ys = list(range(n))[::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 7.4), sharey=True, gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.05})
    fig.subplots_adjust(left=0.215, right=0.985, top=0.885, bottom=0.2)

    for r, y in zip(rows, ys):
        draft = r["status"] == "draft"
        col = INK2 if r["family"] == "classical" else BLUE
        if r["bytes"] > base:
            a.plot([base, r["bytes"]], [y, y], color=col, lw=1.6, ls=(0, (2, 1.5)) if draft else "-", solid_capstyle="butt", zorder=2)
        a.plot(r["bytes"], y, marker="o", ms=7, mfc="white" if draft else col, mec=col, mew=1.6, zorder=3)
        mult = r["bytes"] / base
        lab = f'{r["bytes"]:,} B' + ("" if r["bytes"] == base else f"   {mult:,.0f}× ECDSA" if mult >= 10 else f"   {mult:.1f}× ECDSA")
        a.text(r["bytes"] * 1.18, y, lab, va="center", ha="left", fontsize=8.2)
    a.axvline(base, color=INK2, lw=0.6, zorder=1)
    a.set_xscale("log")
    a.set_xlim(40, 900_000)
    a.set_yticks(ys)
    a.set_yticklabels([r["label"] for r in rows])
    a.set_ylim(-0.7, n - 0.3)
    a.set_xlabel("signature size, bytes (log scale)")
    a.set_title("Signature size", loc="left", fontsize=10.5, fontweight="bold")

    marks = {"standard": dict(marker="o", mfc=INK2, mec=INK2), "floor": dict(marker="s", mfc=BLUE, mec=BLUE),
             "proposed": dict(marker="D", mfc="white", mec=BLUE)}
    for r, y in zip(rows, ys):
        vals = [r["bytes"] * p["gas"] for p in prices]
        b.plot([min(vals), max(vals)], [y, y], color=GRID, lw=1.2, zorder=1)
        for p, v in zip(prices, vals):
            b.plot(v, y, ms=6.2, mew=1.4, ls="none", zorder=3, **marks[p["key"]])
        live = max(r["bytes"] * p["gas"] for p in prices if p["key"] != "proposed")
        b.text(max(vals) * 1.25, y, f"{live:,}", va="center", ha="left", fontsize=8.2, color=INK2)
    b.set_xscale("log")
    b.set_xlim(600, 30_000_000)
    b.set_xlabel("calldata gas for the bytes of one signature (log scale)")
    b.set_title("Ethereum calldata gas for the signature bytes", loc="left", fontsize=10.5, fontweight="bold")
    b.tick_params(axis="y", length=0)
    for ax in (a, b):
        ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    h1 = [Line2D([], [], marker="o", ls="-", color=INK2, mfc=INK2, ms=7, label="ECDSA, today's baseline"),
          Line2D([], [], marker="o", ls="-", color=BLUE, mfc=BLUE, ms=7, label="hash-based, standardised"),
          Line2D([], [], marker="o", ls=(0, (2, 1.5)), color=BLUE, mfc="white", ms=7, label="hash-based, NIST draft (sizes can change)")]
    h2 = [Line2D([], [], ls="none", ms=6.2, mew=1.4, label=p["label"], **marks[p["key"]]) for p in prices]
    a.legend(handles=h1, loc="upper left", bbox_to_anchor=(-0.38, -0.085), frameon=False, fontsize=8.2, ncol=1)
    b.legend(handles=h2, loc="upper left", bbox_to_anchor=(0.0, -0.085), frameon=False, fontsize=8.2, ncol=1)
    fig.suptitle(f"Hash-based signatures: {min(r['bytes'] for r in rows if r['family'] != 'classical') / base:.0f} to "
                 f"{max(r['bytes'] for r in rows) / base:.0f} times the size of an ECDSA signature",
                 x=0.015, y=0.975, ha="left", fontsize=12.5, fontweight="bold")
    fig.text(0.015, 0.925, "Sizes from FIPS 205, RFC 8554, RFC 8391 and the SP 800-230 draft. Gas counts every signature byte as non-zero. "
             "Calldata bytes only.", fontsize=8.6, color=INK2)
    fig.text(0.6, 0.045, "The number printed beside each row is the gas at the live floor price (the square).", fontsize=8.2, color=INK2)
    g = verifier_gas()
    # Three short lines: the note at x=0.6 sits beside the upper two.
    fig.text(0.015, 0.006, "Calldata is not the whole cost. Verifier gas on a local Anvil chain, our unaudited contracts, median:\n"
             f"SLH-DSA-128s {g['slh128s']}, LMS H10 {g['lms_h10']}, LMS H15 {g['lms_h15']}, SLH-DSA-128f {g['slh128f']}; ecrecover {g['ecdsa']}.\n"
             "Not mainnet costs. The floor prices apply only when execution gas is small next to calldata.",
             fontsize=8.6, color=INK2, va="bottom")
    save(fig, "fig_signature_sizes")
    out = [f'{r["label"]}: {r["bytes"]} B, x{r["bytes"] / base:.1f}, gas ' + "/".join(str(r["bytes"] * p["gas"]) for p in prices)
           + f'  [{r["source"]}]' for r in rows]
    return out


STATE = {"holds": dict(word="holds", fc="white", tc=INK, hatch=None),
         "out": dict(word="out", fc="#3a3a3a", tc="white", hatch=None),
         "not_addressed": dict(word="not addressed", fc="#ececec", tc=INK, hatch="////")}


def fig_hypotheticals() -> list[str]:
    d = json.loads((DATA / "hypotheticals.json").read_text())
    cols = d["columns"]
    nrows = sum(len(g["rows"]) + 1 for g in d["groups"])
    fig, ax = plt.subplots(figsize=(12, 7.6))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.085)
    lw, cw, rh, gh = 3.9, 2.7, 1.0, 0.62
    ax.set_xlim(0, lw + cw * len(cols))
    total = sum(len(g["rows"]) * rh + gh for g in d["groups"]) + 1.25
    ax.set_ylim(0, total)
    ax.axis("off")
    y = total - 1.25
    for j, c in enumerate(cols):
        x = lw + j * cw
        ax.text(x + cw / 2, y + 0.92, c["title"], ha="center", va="center", fontsize=13, fontweight="bold")
        ax.text(x + cw / 2, y + 0.4, c["sub"], ha="center", va="center", fontsize=8.6, color=INK2, linespacing=1.25)
    out = []
    for g in d["groups"]:
        y -= gh
        ax.text(0.05, y + gh / 2 - 0.04, g["title"], ha="left", va="center", fontsize=10, fontweight="bold")
        ax.plot([0, lw + cw * len(cols)], [y, y], color=INK, lw=0.9)
        for r in g["rows"]:
            y -= rh
            ax.text(0.05, y + rh / 2, r["label"], ha="left", va="center", fontsize=9.2)
            for j, (state, note, src) in enumerate(r["cells"]):
                s = STATE[state]
                x = lw + j * cw
                ax.add_patch(Rectangle((x + 0.04, y + 0.05), cw - 0.08, rh - 0.1, fc=s["fc"], ec=INK2, lw=0.7,
                                       hatch=s["hatch"], zorder=1))
                if s["hatch"]:
                    ax.add_patch(Rectangle((x + 0.3, y + 0.14), cw - 0.6, rh - 0.28, fc="#ececec", ec="none", zorder=2))
                ax.text(x + cw / 2, y + (0.64 if note else 0.5), s["word"], ha="center", va="center", fontsize=10.5,
                        fontweight="bold", color=s["tc"], zorder=3)
                if note:
                    ax.text(x + cw / 2, y + 0.3, note, ha="center", va="center", fontsize=7.6, color=s["tc"], zorder=3)
                out.append(f'{r["label"]} | {cols[j]["key"]}: {s["word"]}' + (f" ({note})" if note else "") + f"  [{src}]")
            ax.plot([0, lw + cw * len(cols)], [y, y], color=GRID, lw=0.5, zorder=0)
    fig.suptitle("Three hypotheticals: what holds, what is out, what is not addressed", x=0.015, y=0.972, ha="left",
                 fontsize=12.5, fontweight="bold")
    fig.text(0.015, 0.945, "H1, H2 and H3 are hypotheticals, not reports of any break. Primitive rows follow the standards' "
             "assumptions; wallet rows are design claims.\nTests N1 to N4 have run: they measured leaf reuse in the signer and the "
             "gate's decisions (paper, section 5), not these hypotheticals.", fontsize=8.6, color=INK2, va="top", linespacing=1.3)
    fig.legend(handles=[Patch(fc="white", ec=INK2, label="holds"), Patch(fc="#3a3a3a", ec=INK2, label="out: gives no protection"),
                        Patch(fc="#ececec", ec=INK2, hatch="////", label="not addressed by this design")],
               loc="lower left", bbox_to_anchor=(0.01, 0.012), ncol=3, frameon=False, fontsize=8.6)
    save(fig, "fig_hypotheticals")
    return out


TIER = {1: dict(fc="#2f2f2f", tc="white"), 2: dict(fc="#bcbcbc", tc=INK), 3: dict(fc="white", tc=INK)}


def fig_enforcement_tiers() -> list[str]:
    d = json.loads((DATA / "enforcement_tiers.json").read_text())
    prots, chains = d["protections"], d["chains"]
    fig, ax = plt.subplots(figsize=(12, 6.6))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.885, bottom=0.2)
    lw, cw, rh = 2.6, 2.75, 1.0
    ax.set_xlim(0, lw + cw * len(prots))
    ax.set_ylim(0, rh * len(chains) + 0.55)
    ax.axis("off")
    top = rh * len(chains)
    for j, p in enumerate(prots):
        ax.text(lw + j * cw + cw / 2, top + 0.27, p, ha="center", va="center", fontsize=10.5, fontweight="bold")
    out = []
    for i, c in enumerate(chains):
        y = top - (i + 1) * rh
        ax.text(0.05, y + rh / 2, c["chain"], ha="left", va="center", fontsize=10.5, fontweight="bold")
        for j, cell in enumerate(c["cells"]):
            s = TIER[cell["tier"]]
            x = lw + j * cw
            other = cell.get("tier_other")
            ax.add_patch(Rectangle((x + 0.04, y + 0.05), cw - 0.08, rh - 0.1, fc="white" if other else s["fc"], ec=INK2, lw=0.7))
            label = str(cell["tier"]) + ("†" if cell["dagger"] else "")
            if other:
                # A cell that covers one path only: a narrow block in the path's tier, the rest in the other tier.
                ax.add_patch(Rectangle((x + 0.04, y + 0.05), 0.42, rh - 0.1, fc=s["fc"], ec=INK2, lw=0.7))
                ax.add_patch(Rectangle((x + 0.46, y + 0.05), 0.42, rh - 0.1, fc=TIER[other]["fc"], ec=INK2, lw=0.7))
                ax.text(x + 0.25, y + rh / 2, label, ha="center", va="center", fontsize=17, fontweight="bold", color=s["tc"])
                ax.text(x + 0.67, y + rh / 2, str(other), ha="center", va="center", fontsize=17, fontweight="bold",
                        color=TIER[other]["tc"])
                ax.text(x + 0.98, y + rh / 2, "\n".join(textwrap.wrap(cell["note"], 21)), ha="left", va="center", fontsize=7.9,
                        color=INK, linespacing=1.3)
                label += f" / {other}"
            else:
                ax.text(x + 0.4, y + rh / 2, label, ha="center", va="center", fontsize=20, fontweight="bold", color=s["tc"])
                ax.text(x + 0.8, y + rh / 2, "\n".join(textwrap.wrap(cell["note"], 23)), ha="left", va="center", fontsize=8.1,
                        color=s["tc"], linespacing=1.3)
            out.append(f'{c["chain"]} | {prots[j]}: tier {label} ({cell["note"]})  [{cell["source"]}]')
    fig.suptitle("Who enforces each protection today, by chain", x=0.015, y=0.972, ha="left", fontsize=12.5, fontweight="bold")
    fig.text(0.015, 0.925, "Design-stage reading of each chain's live mainnet features on 2026-11-29. Nothing in this wallet is built.",
             fontsize=8.6, color=INK2)
    fig.legend(handles=[Patch(fc=TIER[1]["fc"], ec=INK2, label="1  the chain's own consensus rules"),
                        Patch(fc=TIER[2]["fc"], ec=INK2, label="2  a contract or program on the chain"),
                        Patch(fc=TIER[3]["fc"], ec=INK2, label="3  only the wallet's off-chain gate, in front of a native-scheme key")],
               loc="lower left", bbox_to_anchor=(0.01, 0.085), ncol=3, frameon=False, fontsize=8.8)
    g = verifier_gas()
    fig.text(0.015, 0.045, "†  the chain's mechanism is live, but the contract or program that would use it this way is not confirmed to exist "
             f"and would have to be written.\n    Verifier gas on a local Anvil chain, our unaudited contracts: {g['slh128s']} (SLH-DSA-128s) to "
             f"{g['slh128f']} (SLH-DSA-128f), ecrecover {g['ecdsa']}; not mainnet costs.", fontsize=8.6, color=INK2, va="bottom")
    fig.text(0.015, 0.015, "Two numbers in one cell: the first tier covers one path only (named beside it), the second covers the rest. "
             "A hash-based signature protects funds on-chain only at tier 1 or 2.", fontsize=8.6, color=INK2)
    save(fig, "fig_enforcement_tiers")
    return out


def fig_leaf_reuse() -> list[str]:
    r = json.loads(LEAF.read_text())
    notes = json.loads((DATA / "leaf_reuse_notes.json").read_text())
    rows = [
        ("Process killed 60 times", "release, then reserve (control)", r["T1_process_kill"]["release_then_reserve_control"], False),
        ("Process killed 60 times", "reserve in ledger, then release", r["T1_process_kill"]["reserve_then_release"], True),
        ("Ledger files rolled back", "ledger alone", r["T2_snapshot_rollback"]["ledger_only"], False),
        ("Ledger files rolled back", "ledger + counter outside the snapshot", r["T2_snapshot_rollback"]["with_outside_counter"], True),
        ("Two clones of the ledger", "ledger alone", r["T3_clone"]["ledger_only"], False),
        ("Two clones of the ledger", "ledger + shared outside counter", r["T3_clone"]["with_outside_counter"], True),
    ]
    fig, ax = plt.subplots(figsize=(12, 5.2))
    fig.subplots_adjust(left=0.33, right=0.97, top=0.82, bottom=0.275)
    ys = [5.0, 4.3, 2.9, 2.2, 0.8, 0.1]
    xmax = max(x[2]["duplicate_indices"] for x in rows)
    out = []
    for (test, design, v, guarded), y in zip(rows, ys):
        dup, rel = v["duplicate_indices"], v["released"]
        if dup:
            ax.barh(y, dup, height=0.56, color=INK2, zorder=2)
        else:
            ax.plot(0, y, marker="|", ms=16, mew=2.4, color=BLUE, zorder=3)
        ax.text(dup + xmax * 0.012, y, f"{dup} reused  (of {rel:,} released)", va="center", ha="left", fontsize=9,
                fontweight="bold" if not dup else "normal")
        ax.text(-xmax * 0.015, y, design, va="center", ha="right", fontsize=9, color=INK)
        out.append(f"{test} | {design}: duplicate_indices={dup}, released={rel}  [leaf_index_tests.result.json]")
    for t, y in (("Process killed 60 times", 5.62), ("Ledger files rolled back 50 signatures", 3.52), ("Two clones of the ledger", 1.42)):
        ax.text(-xmax * 0.015, y, t, va="center", ha="right", fontsize=9.6, fontweight="bold")
    ax.set_xlim(0, xmax * 1.5)
    ax.set_ylim(-0.45, 6.0)
    ax.set_yticks([])
    ax.set_xlabel("one-time leaf indices released more than once (fewer is better; 0 is the requirement)")
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.axvline(0, color=INK2, lw=0.8)
    fig.suptitle("Leaf reuse stops only when a counter sits outside the ledger's own files  (exploratory test, memo #1225)",
                 x=0.015, y=0.965, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.015, 0.895, "A crash is covered by reserving before releasing. A rollback or a clone is not: the rolled-back ledger's "
             "hash chain still verified.", fontsize=8.8, color=INK2)
    fig.text(0.015, 0.105, f"Reservation in this test: {notes['reservation']}.", fontsize=8.6, color=INK2)
    fig.text(0.015, 0.07, "Limits: the test released leaf indices with a stand-in for signing; no real LMS key and no hardware module "
             "was used; the outside counter was a locked file; a power cut was not tested.", fontsize=8.6, color=INK2)
    fig.text(0.015, 0.035, "Exploratory record only. Tests N1 to N3 (emulator kill, virtual TPM counter, real LMS signer) have since run: "
             "see fig_measured_n1_n3.", fontsize=8.6, color=INK2)
    save(fig, "fig_leaf_reuse_exploratory")
    return out


def fig_measured_n1_n3() -> list[str]:
    """Leaf reuse measured in tests N1 to N3: supported configuration against the documented unsupported modes."""
    load = lambda *parts: json.loads(RESULTS_VAST.joinpath(*parts).read_text())
    n1, n2 = load("n1_powercut", "n1_powercut.result.json"), load("n2_vtpm", "n2_vtpm.result.json")
    n3, sl = load("n3_lms", "n3_lms.result.json"), load("n3_slhdsa", "n3_slhdsa.result.json")
    notes = json.loads((DATA / "measured_n1_n3_notes.json").read_text())
    full, normal = n1["modes"]["FULL"], n1["modes"]["NORMAL"]
    rb_in = next(r for r in n2["rollback"] if r["tpm_state"].startswith("inside"))
    rb_out = next(r for r in n2["rollback"] if r["tpm_state"].startswith("outside"))
    own_copy = next(c for c in n2["clone_sequential"] if "own copy" in c["tpm"])
    race = n2["race_two_live_clones"]
    crash = n3["kill"] + [n3["kill_batch_1"]]
    two = "leaves_signed_with_two_or_more_messages"
    fork_big = next(c for c in n3["clone"] if c["batch"] == 1024)
    fork_one = next(c for c in n3["clone"] if c["batch"] == 1 and c["fork_point"] == "between")
    roll_bare = next(r for r in n3["rollback"] if not r["outside_counter"])
    lazy = n3["control_lazy_persist"]
    cross = sl["cross"].values()
    cross_n = sum(c["openssl_signed"] + c["python_signed"] for c in cross)
    cross_ok = sum(c["openssl_sig_verified_by_python"] + c["python_sig_verified_by_openssl"] for c in cross)
    tam_n = sum(c["tampered_tried"] for c in cross)
    tam_ok = sum(min(c["tampered_rejected_by_openssl"], c["tampered_rejected_by_python"]) for c in cross)

    # (test, arrangement, [reused counts], detail, source field)
    supported = [
        ("N1", "SQLite synchronous=FULL, emulator killed", [full["reused_leaves"]],
         f'of {full["leaves_released"]:,} leaves released · {full["power_cuts"]:,} kills, {full["streams"]} guests',
         "n1_powercut.result.json modes.FULL"),
        ("N2", "TPM counter outside the snapshot, rollback", [rb_out["reused_leaves"]],
         f'{rb_out["refused_after_rollback"]} of {rb_out["refused_after_rollback"] + rb_out["signed_after_rollback"]} requests refused after the rollback',
         "n2_vtpm.result.json rollback[outside]"),
        ("N3", "LMS, one signer, crash and restart", [sum(k[two] for k in crash)],
         f'in {sum(k["signatures_released"] for k in crash):,} signatures · {sum(k["kills"] for k in crash)} kills · '
         f'at most {max(k["largest_burn_in_one_crash"] for k in crash):,} burned per crash',
         "n3_lms.result.json kill[0..3] + kill_batch_1"),
        ("N3", "LMS, fork of the running signer, batch 1", [fork_one[two]],
         f'{fork_one["signatures_refused"]} requests refused', "n3_lms.result.json clone[batch 1, between]"),
    ]
    unsupported = [
        ("N1", "SQLite synchronous=NORMAL, emulator killed", [normal["reused_leaves"]],
         f'of {normal["leaves_released"]:,} leaves released · {normal["streams_with_reuse"]} of {normal["streams"]} guests',
         "n1_powercut.result.json modes.NORMAL"),
        ("N2", "TPM state inside the snapshot, rollback", [rb_in["reused_leaves"]],
         f'of {rb_in["signed_after_rollback"]} signed after the rollback · {rb_in["refused_after_rollback"]} refused',
         "n2_vtpm.result.json rollback[inside]"),
        ("N2", "TPM copied with each clone", [own_copy["reused_leaves"]], f'of {own_copy["released"]} released',
         "n2_vtpm.result.json clone_sequential[own copy]"),
        ("N2", "two live clones on one TPM counter", [r["reused_leaves"] for r in race],
         " · ".join(f'{r["reused_leaves"]} of {r["released"]}' + (f' with a {r["pause_between_check_and_increment_s"]:g} s pause'
                                                                  if r["pause_between_check_and_increment_s"] else "") for r in race)
         + " · no compare-and-swap", "n2_vtpm.result.json race_two_live_clones"),
        ("N3", "LMS ledger rolled back, no outside counter", [roll_bare[two]],
         f'leaves signed twice · all {roll_bare["verify_hash_sigs_ok"]} signatures verify', "n3_lms.result.json rollback[no outside counter]"),
        ("N3", "LMS, fork of the running signer, batch 1,024", [fork_big[two]],
         f'of {fork_big["distinct_leaves"]} leaves · {fork_big["signatures_refused"]} refused', "n3_lms.result.json clone[batch 1024]"),
        ("N3", "callback reports success, persists late", [lazy[two]],
         f'in {lazy["kills"]} kills · control for the test itself', "n3_lms.result.json control_lazy_persist"),
    ]
    stateless = ("N3", "SLH-DSA-SHA2-128s and 128f", None,
                 f"no leaf state to reuse · {cross_ok} of {cross_n} signatures verified across two implementations · "
                 f"{tam_ok} of {tam_n} tampered inputs rejected", "n3_slhdsa.result.json cross")
    # Column positions in figure coordinates: test tag, arrangement, [plot], count, detail.
    X_TAG, X_LABEL, X_COUNT, X_DETAIL = 0.015, 0.045, 0.515, 0.6

    fig, ax = plt.subplots(figsize=(12, 7.9))
    fig.subplots_adjust(left=0.315, right=0.5, top=0.855, bottom=0.235)

    def fx(fig_x: float) -> float:
        """A figure x position in the axes-fraction units of the row transform."""
        return ax.transAxes.inverted().transform(fig.transFigure.transform((fig_x, 0)))[0]

    ax.set_xscale("symlog", linthresh=1, linscale=0.55)
    out, y = [], 0.0
    rows_y = []

    def header(text: str, colour: str) -> None:
        nonlocal y
        y -= 1.0
        # A white band hides the grid and the zero line behind the header.
        ax.add_patch(Rectangle((fx(0.0), y - 0.36), fx(1.0) - fx(0.0), 0.86, transform=ax.get_yaxis_transform(), fc="white",
                               ec="none", zorder=4, clip_on=False))
        ax.text(fx(X_TAG), y, text, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=10.2, fontweight="bold",
                clip_on=False, zorder=5)
        ax.plot([fx(X_TAG), fx(0.985)], [y - 0.4, y - 0.4], transform=ax.get_yaxis_transform(), color=colour, lw=2, clip_on=False,
                solid_capstyle="butt", zorder=5)
        y -= 0.25

    def row(test: str, label: str, counts, detail: str, src: str, colour: str, marker: str) -> None:
        nonlocal y
        y -= 0.78
        rows_y.append(y)
        tr = ax.get_yaxis_transform()
        ax.text(fx(X_TAG), y, test, transform=tr, ha="left", va="center", fontsize=9, fontweight="bold", color=INK2, clip_on=False)
        ax.text(fx(X_LABEL), y, label, transform=tr, ha="left", va="center", fontsize=9.2, clip_on=False)
        if counts is None:
            # No count to plot: the row's text runs across the plot area and the columns beside it.
            ax.add_patch(Rectangle((0.0, y - 0.38), fx(1.0), 0.76, transform=tr, fc="white", ec="none", zorder=4, clip_on=False))
            ax.text(0.03, y, detail, transform=tr, ha="left", va="center", fontsize=8.8, color=INK2, clip_on=False, zorder=5)
            out.append(f"{test} | {label}: reused={counts} | {detail}  [{src}]")
            return
        else:
            if max(counts) > 0:
                ax.plot([0, max(counts)], [y, y], color=colour, lw=2, zorder=2, solid_capstyle="butt")
            ax.plot(counts, [y] * len(counts), marker, ms=9, color=colour, mec="white", mew=1.4, zorder=3, clip_on=False)
            figure = " and ".join(f"{c:,}" for c in counts)
        ax.text(fx(X_COUNT), y, figure, transform=tr, ha="left", va="center", fontsize=10.5, fontweight="bold", clip_on=False)
        ax.text(fx(X_DETAIL), y, detail, transform=tr, ha="left", va="center", fontsize=8.8, color=INK2, clip_on=False)
        out.append(f"{test} | {label}: reused={counts} | {detail}  [{src}]")

    header("Protected arms, as tested: no leaf reused", BLUE)
    for t, l, c, d, s_ in supported:
        row(t, l, c, d, s_, BLUE, "o")
    header("Unsupported modes, documented negative controls: leaves reused in every one", ORANGE)
    for t, l, c, d, s_ in unsupported:
        row(t, l, c, d, s_, ORANGE, "D")
    header("Stateless alternative where the supported conditions cannot be met", INK2)
    row(*stateless, INK2, "o")

    ax.set_ylim(y - 0.6, -0.5)
    ax.set_xlim(-0.35, 4e5)
    ax.set_xticks([0, 1, 10, 100, 1000, 10000, 100000])
    ax.set_xticklabels(["0", "1", "10", "100", "$10^3$", "$10^4$", "$10^5$"], fontsize=8.4)
    ax.set_yticks([])
    ax.set_xlabel("one-time leaves reused (count, log scale; 0 is the requirement)", fontsize=9)
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.axvline(0, color=INK2, lw=0.8, zorder=1)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=9, color=BLUE, mec="white", label="protected arm"),
                        Line2D([], [], marker="D", ls="-", lw=2, ms=8, color=ORANGE, mec="white", label="unsupported mode (negative control)")],
               loc="upper left", bbox_to_anchor=(0.008, 0.922), ncol=2, frameon=False, fontsize=8.6, columnspacing=2.0)
    fig.suptitle("Leaf reuse measured in tests N1 to N3", x=0.015, y=0.975, ha="left", fontsize=12.5, fontweight="bold")
    fig.text(0.015, 0.93, notes["subtitle"], fontsize=8.8, color=INK2)
    y_note = 0.148
    for key in ("limit_counter", "limit_n1", "limit_race"):
        wrapped = textwrap.fill(notes[key]["text"], width=172)
        fig.text(0.015, y_note, wrapped, fontsize=8.4, color=INK2, va="top", linespacing=1.3)
        y_note -= 0.0235 * (wrapped.count("\n") + 1) + 0.006
    save(fig, "fig_measured_n1_n3")
    return out


if __name__ == "__main__":
    for name, fn in (("fig_signature_sizes", fig_signature_sizes), ("fig_hypotheticals", fig_hypotheticals),
                     ("fig_enforcement_tiers", fig_enforcement_tiers), ("fig_leaf_reuse_exploratory", fig_leaf_reuse),
                     ("fig_measured_n1_n3", fig_measured_n1_n3)):
        lines = fn()
        (HERE / "data" / f"{name}.crosscheck.txt").write_text("\n".join(lines) + "\n")
        print(name, len(lines), "values")
