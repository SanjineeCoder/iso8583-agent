"""Charts for the demo notebook. Everything here is drawn from the agent's own reports or from results/evaluation.json;
nothing is typed in. matplotlib is used only here (the agent package itself stays standard-library only)."""
import random
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

from iso8583_agent import evaluate
from iso8583_agent.actions import ApprovalGate
from iso8583_agent.agent import RESOLVED
from iso8583_agent.bayes import CONFIDENT_POSTERIOR
from iso8583_agent.environment import Environment
from iso8583_agent.knowledgebase import ACTION_RISK, Risk
from iso8583_agent.switch import Switch, SwitchParams
from iso8583_agent.taxonomy import FailureClass as F

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .25, "axes.axisbelow": True, "font.size": 9})
BLUE, ORANGE, GREEN, RED, GREY, PURPLE = "#2b6cb0", "#dd8a1f", "#2f855a", "#c53030", "#8a8f98", "#6b46c1"
RISK_COLOR = {Risk.INFORM: GREY, Risk.LOW: BLUE, Risk.HIGH: ORANGE}
CLASSES = list(F)
SHORT = {F.MALFORMED_FIELD: "1 malformed", F.MISSING_MANDATORY_FIELD: "2 missing field", F.SECURITY_MAC_FAILURE: "3 MAC/security",
         F.TIMEOUT: "4 timeout", F.ISSUER_UNAVAILABLE: "5 issuer down", F.INSUFFICIENT_FUNDS: "6 funds", F.INVALID_PIN: "7 PIN",
         F.EXPIRED_OR_RESTRICTED_CARD: "8 card", F.REVERSAL_PROBLEM: "9 reversal", F.ROUTING_FAILURE: "10 routing"}
SHORT_NAME = {c.name: SHORT[c] for c in CLASSES}
SYSTEM_LABEL = {"A": "A code lookup", "B": "B rules only", "C": "C full agent (frozen)", "L": "L learner",
                "L+memory": "L + case memory", "L+feedback": "L + engineer feedback"}
SYSTEM_COLOR = {"A": GREY, "B": ORANGE, "C": BLUE, "L": GREEN, "L+memory": PURPLE, "L+feedback": RED}


def _short(name):
    return SHORT_NAME.get(name, name)


# ---------------------------------------------------------------------------------------------------- 1. the system
def architecture():
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.set_xlim(0, 11); ax.set_ylim(0, 5.6); ax.axis("off"); ax.grid(False)

    def box(x, y, w, h, title, lines, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=color, ec="none", alpha=.14))
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc="none", ec=color, lw=1.6))
        ax.text(x + .15, y + h - .28, title, fontsize=11, weight="bold", color=color, va="center")
        for k, line in enumerate(lines):
            ax.text(x + .15, y + h - .62 - k * .3, line, fontsize=8.6, va="center")

    def arrow(a, b, text=""):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, lw=1.6, color="#444", connectionstyle="arc3,rad=0"))
        if text:
            ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + .13, text, ha="center", fontsize=8, color="#444", style="italic")

    box(.2, 3.05, 3.3, 2.2, "1  PERCEIVE", ["parser, trace: read the message", "validator: field and BIN checks", "rules + 50 signatures: facts, noisy-OR",
                                            "features: 11 cause-level signals", "(no raw data leaves this stage)"], BLUE)
    box(3.9, 3.05, 3.3, 2.2, "2  REASON", ["naive Bayes: posterior over 10 classes", "novelty: 'nothing explains this'",
                                          "policy: probe by information gain / cost", "case memory: similar past cases",
                                          "thresholds calibrated on DEV only"], GREEN)
    box(7.6, 3.05, 3.2, 2.2, "3  ACT", ["probes: echo test, retry (low risk)", "repairs: add / fix field, key exchange",
                                       "gate: high risk needs a human", "escalate with the diagnosis", "environment executes, never the agent"], ORANGE)
    box(3.9, .3, 3.3, 2.0, "4  LEARN", ["verified outcomes only (retry approved?)", "error-driven: right answers teach nothing", "priors never change, likelihoods do",
                                       "engineer label on handed-over cases"], PURPLE)
    arrow((3.55, 4.15), (3.85, 4.15)); arrow((7.25, 4.15), (7.55, 4.15)); arrow((9.2, 3.0), (7.3, 1.8), "outcome"); arrow((5.55, 2.4), (5.55, 3.0)); ax.text(5.7, 2.7, "updated beliefs", fontsize=8, color="#444", style="italic")
    ax.text(1.9, 1.6, "Simulated switch\n(DEV world = the agent's beliefs,\nTEST world = held-out codes, BINs,\na shorter wait)", ha="center", va="center", fontsize=8.6,
            bbox=dict(boxstyle="round", fc="#f4f4f4", ec="#999"))
    ax.text(9.2, 1.5, "Evaluation harness\nbaselines A, B, C, learner L\nbootstrap CIs, paired differences\nlearning curve, robustness, drift", ha="center", va="center",
            fontsize=8.6, bbox=dict(boxstyle="round", fc="#f4f4f4", ec="#999"))
    ax.set_title("perceive, reason, act, learn: the agent and what surrounds it", fontsize=12, weight="bold", loc="left")
    fig.tight_layout()
    return fig


def failure_classes():
    """The ten classes with their intended handling and whether the agent may act alone (read from the knowledge base)."""
    from iso8583_agent.knowledgebase import FAILURE_CLASSES
    rows = []
    for cls in CLASSES:
        info = FAILURE_CLASSES[cls]
        risks = [ACTION_RISK[a] for a in info.actions]
        top = Risk.HIGH if Risk.HIGH in risks else Risk.LOW if Risk.LOW in risks else Risk.INFORM
        rows.append((SHORT[cls], " > ".join(info.actions), top))
    fig, ax = plt.subplots(figsize=(11, .42 * len(rows) + .9))
    ax.axis("off"); ax.grid(False)
    for k, (name, acts, risk) in enumerate(rows):
        y = len(rows) - k
        ax.add_patch(plt.Rectangle((0, y - .4), .18, .8, fc=RISK_COLOR[risk], ec="none"))
        ax.text(.22, y, name, va="center", weight="bold"); ax.text(1.7, y, acts.lower().replace("_", " "), va="center", fontsize=8.5)
    ax.set_xlim(0, 9); ax.set_ylim(.2, len(rows) + .9)
    ax.legend(handles=[Patch(fc=RISK_COLOR[Risk.LOW], label="agent may act alone"), Patch(fc=RISK_COLOR[Risk.HIGH], label="needs a human's approval"),
                       Patch(fc=RISK_COLOR[Risk.INFORM], label="hand over only")], loc="upper right", ncol=3, frameon=False, fontsize=8)
    ax.set_title("The ten failure classes and the agent's intended handling", loc="left", weight="bold")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------------------- 2. one case
def beliefs(items, top=5):
    """items: [(title, Posterior)]. Horizontal bars of the top classes; the dashed line is the 'confident' bar."""
    fig, axes = plt.subplots(1, len(items), figsize=(4.6 * len(items), 3.0), sharex=True)
    axes = [axes] if len(items) == 1 else list(axes)
    for ax, (title, post) in zip(axes, items):
        ranked = post.ranking[:top][::-1]
        ax.barh([SHORT[c] for c, _ in ranked], [p for _, p in ranked], color=[BLUE if p == ranked[-1][1] else "#b8c4d6" for _, p in ranked])
        ax.axvline(CONFIDENT_POSTERIOR, color=RED, ls="--", lw=1)
        for y, (_, p) in enumerate(ranked):
            ax.text(p + .01, y, f"{p:.0%}", va="center", fontsize=8)
        ax.set_xlim(0, 1.08); ax.set_title(title, fontsize=9, loc="left"); ax.grid(axis="y", alpha=0)
    axes[0].text(CONFIDENT_POSTERIOR + .01, -.62, "confident bar", color=RED, fontsize=7.5)
    fig.tight_layout()
    return fig


def timelines(items):
    """items: [(title, Report)]. One row per case: the actions in order, coloured by risk; red outline = refused by the gate."""
    fig, ax = plt.subplots(figsize=(11, .62 * len(items) + 1.1))
    for row, (title, r) in enumerate(items):
        y = len(items) - row
        ax.text(-.15, y, title, ha="right", va="center", fontsize=8.5)
        for k, (name, ran) in enumerate(r.actions):
            risk = ACTION_RISK[name.split(" ")[0]] if name.split(" ")[0] in ACTION_RISK else Risk.LOW
            ax.add_patch(FancyBboxPatch((k * 1.55, y - .24), 1.4, .48, boxstyle="round,pad=0.02,rounding_size=0.08",
                                        fc=RISK_COLOR[risk] if ran else "white", ec=RED if not ran else RISK_COLOR[risk], lw=1.6, ls="-" if ran else "--"))
            ax.text(k * 1.55 + .7, y, name.lower().replace("_", " "), ha="center", va="center", fontsize=7.3, color="white" if ran else RED)
        for name in r.blocked:                                   # a refused action never shows up in `actions` as run
            pass
        k = len(r.actions)
        ax.text(k * 1.55 + .1, y, "resolved" if r.outcome == RESOLVED else "handed over", va="center", weight="bold",
                color=GREEN if r.outcome == RESOLVED else ORANGE, fontsize=8.5)
    ax.set_xlim(-.2, 9); ax.set_ylim(.2, len(items) + .8); ax.axis("off"); ax.grid(False)
    ax.legend(handles=[Patch(fc=RISK_COLOR[Risk.LOW], label="low risk, ran"), Patch(fc=RISK_COLOR[Risk.HIGH], label="high risk, ran (human approved)"),
                       Patch(fc=RISK_COLOR[Risk.INFORM], label="hand over"), Patch(fc="white", ec=RED, ls="--", label="refused by the gate")],
              loc="lower right", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(1, -.12))
    ax.set_title("What the agent did, step by step", loc="left", weight="bold")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------------------- 3. live runs
def run_reports(agent, cases, world, seed=1, approve=True, feedback=False):
    out = []
    for i, c in enumerate(cases):
        env = Environment(Switch(c, world, random.Random(seed * 1_000_003 + i), SwitchParams()), ApprovalGate(evaluate.APPROVER if approve else None))
        r = agent.handle(env)
        if feedback and c.label is not None:
            agent.learn_from_engineer(r, c.label)
        out.append(r)
    return out


def action_heatmap(cases, reports, title):
    names = sorted({n.split(" ")[0] for r in reports for n, ran in r.actions if ran})
    mat = [[0.0] * len(names) for _ in CLASSES]
    count = Counter(c.label for c in cases)
    for c, r in zip(cases, reports):
        for n, ran in r.actions:
            if ran and n.split(" ")[0] in names:
                mat[CLASSES.index(c.label)][names.index(n.split(" ")[0])] += 1 / count[c.label]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=max(1, max(map(max, mat))), aspect="auto"); ax.grid(False)
    ax.set_xticks(range(len(names))); ax.set_xticklabels([n.lower().replace("_", " ") for n in names], rotation=30, ha="right")
    ax.set_yticks(range(len(CLASSES))); ax.set_yticklabels([SHORT[c] for c in CLASSES])
    for i in range(len(CLASSES)):
        for j in range(len(names)):
            if mat[i][j] > .004:
                ax.text(j, i, f"{mat[i][j]:.1f}", ha="center", va="center", fontsize=7.5, color="white" if mat[i][j] > .6 else "black")
    ax.set_title(title + " (actions per case, by true class)", loc="left", weight="bold")
    fig.colorbar(im, ax=ax, fraction=.03)
    fig.tight_layout()
    return fig


def outcome_by_class(cases, reports, title):
    """Per true class: resolved / handed over with the right cause / handed over with the wrong cause."""
    tally = defaultdict(lambda: [0, 0, 0])
    for c, r in zip(cases, reports):
        right = r.posterior.top is c.label
        tally[c.label][0 if r.outcome == RESOLVED else 1 if right else 2] += 1
    fig, ax = plt.subplots(figsize=(9, 4.2))
    left = [0] * len(CLASSES)
    for k, (label, color) in enumerate((("resolved", GREEN), ("handed over, right cause", BLUE), ("handed over, wrong cause", RED))):
        vals = [100 * tally[c][k] / max(1, sum(tally[c])) for c in CLASSES]
        ax.barh([SHORT[c] for c in CLASSES], vals, left=left, color=color, label=label)
        left = [a + b for a, b in zip(left, vals)]
    ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("% of cases"); ax.grid(axis="y", alpha=0)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.16), frameon=False)
    ax.set_title(title + ": what happens to each kind of failure", loc="left", weight="bold")
    fig.tight_layout()
    return fig


def reliability(cases, reports, title):
    """When the agent says X% sure, is it right X% of the time?"""
    bins = [(0, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.01)]
    pts = []
    for lo, hi in bins:
        sel = [r.posterior.top is c.label for c, r in zip(cases, reports) if lo <= r.posterior.probs[r.posterior.top] < hi]
        if sel:
            pts.append((sum(r.posterior.probs[r.posterior.top] for c, r in zip(cases, reports) if lo <= r.posterior.probs[r.posterior.top] < hi) / len(sel),
                        sum(sel) / len(sel), len(sel)))
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    ax[0].plot([0, 1], [0, 1], "--", color=GREY, label="perfectly calibrated")
    ax[0].plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=BLUE, label="the agent")
    for x, y, n in pts:
        ax[0].annotate(f"n={n}", (x, y), textcoords="offset points", xytext=(5, -11), fontsize=7)
    ax[0].set_xlabel("stated confidence (final posterior of its top class)"); ax[0].set_ylabel("share actually right"); ax[0].legend(); ax[0].set_title("Calibration", loc="left")
    conf = [r.posterior.probs[r.posterior.top] for r in reports]
    ax[1].hist([[x for x, r, c in zip(conf, reports, cases) if r.posterior.top is c.label], [x for x, r, c in zip(conf, reports, cases) if r.posterior.top is not c.label]],
               bins=20, range=(0, 1), stacked=True, color=[GREEN, RED], label=["right", "wrong"])
    ax[1].axvline(CONFIDENT_POSTERIOR, color="k", ls=":"); ax[1].set_xlabel("final top posterior"); ax[1].set_ylabel("cases"); ax[1].legend(); ax[1].set_title("Where the wrong answers sit", loc="left")
    fig.suptitle(title, weight="bold", x=.01, ha="left")
    fig.tight_layout()
    return fig


def steps_and_probes(cases, reports, title):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    by = defaultdict(list)
    for c, r in zip(cases, reports):
        by[c.label].append(r.steps)
    ax[0].barh([SHORT[c] for c in CLASSES], [sum(by[c]) / max(1, len(by[c])) for c in CLASSES], color=BLUE)
    ax[0].invert_yaxis(); ax[0].set_xlabel("mean actions run per case"); ax[0].grid(axis="y", alpha=0); ax[0].set_title("Effort by class", loc="left")
    probes = Counter(len(r.probes) for r in reports)
    ax[1].bar([str(k) for k in sorted(probes)], [100 * probes[k] / len(reports) for k in sorted(probes)], color=ORANGE)
    ax[1].set_xlabel("probes before acting"); ax[1].set_ylabel("% of cases"); ax[1].set_title("Most cases need no probe at all", loc="left")
    fig.suptitle(title, weight="bold", x=.01, ha="left")
    fig.tight_layout()
    return fig


def learning_in_action(cases, world, today, code="A0", cls=F.SECURITY_MAC_FAILURE, seed=1):
    """Every case of one unseen response code, in order, through a frozen agent and a learning agent."""
    idx = [i for i, c in enumerate(cases) if c.label is cls and c.traces[0].response_code == code]
    sel = [cases[i] for i in idx]
    frozen = evaluate.make_system("C", today)
    learner = evaluate.make_system("L", today, seed=seed)
    rows = {}
    for name, ag in (("frozen", frozen), ("learner", learner)):
        rows[name] = []
        for i, c in zip(idx, sel):
            env = Environment(Switch(c, world, random.Random(seed * 1_000_003 + i), SwitchParams()), ApprovalGate(evaluate.APPROVER))
            rows[name].append(ag.handle(env))
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
    for name, color in (("frozen", GREY), ("learner", GREEN)):
        ax[0].plot(range(1, len(sel) + 1), [r.posterior.probs[cls] for r in rows[name]], "o-", color=color, label=name)
    for k, r in enumerate(rows["learner"]):
        if r.trial:
            ax[0].annotate("one trial,\nlearned", (k + 1, r.posterior.probs[cls]), textcoords="offset points", xytext=(8, -34), fontsize=8, color=GREEN)
    ax[0].set_xlabel(f"the n-th case answered with the unseen code {code}"); ax[0].set_ylabel(f"belief in {SHORT[cls]}"); ax[0].set_ylim(0, 1.05)
    ax[0].legend(); ax[0].set_title("What the agent believes about each new case", loc="left")
    res = {n: [sum(r.outcome == RESOLVED for r in rs) / len(rs), sum(r.novel for r in rs) / len(rs)] for n, rs in rows.items()}
    w = .35
    for j, (lab, col) in enumerate((("resolved", GREEN), ("called novel", ORANGE))):
        ax[1].bar([x + (j - .5) * w for x in range(2)], [100 * res[n][j] for n in ("frozen", "learner")], w, color=col, label=lab)
    ax[1].set_xticks(range(2)); ax[1].set_xticklabels(["frozen", "learner"]); ax[1].set_ylabel(f"% of the {len(sel)} cases"); ax[1].legend(fontsize=8)
    ax[1].set_title("Over all of them", loc="left")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------------------- 4. stored results
def _m(s):
    return s["mean"], s["mean"] - s["low"], s["high"] - s["mean"]


def baselines(res):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, world in zip(axes, ("dev", "test")):
        systems = [s for s in ("A", "B", "C", "L", "L+memory", "L+feedback") if s in res["worlds"][world]["approver_yes"]]
        metrics = (("top1", "top-1"), ("top3", "top-3"), ("good_outcome", "good outcome"))
        w = .8 / len(systems)
        for j, s in enumerate(systems):
            vals = []
            for key, _ in metrics:
                d = res["worlds"][world]["approver_yes"][s]
                vals.append(_m(d[key]) if key in d else (0, 0, 0))
            xs = [k + (j - (len(systems) - 1) / 2) * w for k in range(len(metrics))]
            ax.bar(xs, [100 * v[0] for v in vals], w, yerr=[[100 * v[1] for v in vals], [100 * v[2] for v in vals]], color=SYSTEM_COLOR[s],
                   label=SYSTEM_LABEL[s], capsize=1.5, error_kw={"lw": .8})
        ax.set_xticks(range(len(metrics))); ax.set_xticklabels([m[1] for m in metrics]); ax.set_ylim(40, 101)
        ax.set_title(f"{world.upper()} world" + (" (an upper bound)" if world == "dev" else " (held out: the honest one)"), loc="left")
    axes[0].set_ylabel("% (bars: 95% bootstrap interval)"); axes[1].legend(fontsize=7.5, loc="lower right", ncol=2)
    fig.suptitle("Baselines against the agent. A and B only diagnose, so they have no 'good outcome'.", weight="bold", x=.01, ha="left")
    fig.tight_layout()
    return fig


def confusions(res, world="test"):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7))
    for ax, s in zip(axes, ("A", "B", "C")):
        conf = res["worlds"][world]["approver_yes"][s]["confusion"]
        names = [c.name for c in CLASSES]
        mat = [[conf.get(t, {}).get(p, 0) / max(1, sum(conf.get(t, {}).values())) for p in names] for t in names]
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
        ax.set_xticks(range(10)); ax.set_xticklabels([n.split()[0] for n in map(_short, names)], fontsize=7)
        ax.set_yticks(range(10)); ax.set_yticklabels([_short(n) for n in names] if s == "A" else [""] * 10, fontsize=7.5)
        for i in range(10):
            for j in range(10):
                if mat[i][j] > .04:
                    ax.text(j, i, f"{100 * mat[i][j]:.0f}", ha="center", va="center", fontsize=6.5, color="white" if mat[i][j] > .6 else "black")
        ax.set_title(SYSTEM_LABEL[s], loc="left", fontsize=9.5); ax.set_xlabel("predicted class")
    axes[0].set_ylabel("true class")
    fig.suptitle(f"Confusion matrices, {world.upper()} world (row = true class, % of its cases). The diagonal is right.", weight="bold", x=.01, ha="left")
    fig.tight_layout()
    return fig


def per_class(res):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
    for ax, metric in zip(axes, ("recall", "precision")):
        for j, (world, color) in enumerate((("dev", "#9bb7d4"), ("test", BLUE))):
            pc = res["worlds"][world]["approver_yes"]["C"]["per_class"]
            ax.barh([k + (j - .5) * .4 for k in range(10)], [100 * pc[c.name][metric] for c in CLASSES], .4, color=color, label=world.upper())
        ax.set_yticks(range(10)); ax.set_yticklabels([SHORT[c] for c in CLASSES]); ax.set_xlim(0, 100)
        ax.set_xlabel("%"); ax.set_title(metric, loc="left"); ax.grid(axis="y", alpha=0)
    axes[0].invert_yaxis(); axes[1].legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2, frameon=False)
    fig.suptitle("Agent C per class. The weak spots on TEST are the ones the world changed.", weight="bold", x=.01, ha="left")
    fig.tight_layout()
    return fig


def gate_cost(res):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, world in zip(axes, ("dev", "test")):
        yes = res["worlds"][world]["approver_yes"]["C"]["per_class"]; no = res["worlds"][world]["approver_none"]["C"]["per_class"]
        ax.barh([k - .2 for k in range(10)], [100 * yes[c.name]["resolved"] for c in CLASSES], .4, color=GREEN, label="a human approves")
        ax.barh([k + .2 for k in range(10)], [100 * no[c.name]["resolved"] for c in CLASSES], .4, color=ORANGE, label="nobody to approve")
        ax.set_yticks(range(10)); ax.set_yticklabels([SHORT[c] for c in CLASSES]); ax.set_xlim(0, 100)
        ax.set_xlabel("% resolved by the agent"); ax.set_title(world.upper(), loc="left"); ax.grid(axis="y", alpha=0)
    axes[0].invert_yaxis(); axes[1].legend(loc="upper center", bbox_to_anchor=(.0, -.18), ncol=2, frameon=False, fontsize=8)
    fig.suptitle("The cost of the approval gate: reversal and routing fixes need a person; funds, PIN and card declines can only be handed over", weight="bold", x=.01, ha="left")
    fig.tight_layout()
    return fig


def robustness(res):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharey="row")
    for r, world in enumerate(("dev", "test")):
        for c, (key, label) in enumerate((("robustness_fields", "optional fields dropped"), ("robustness_elapsed", "elapsed time unknown"),
                                         ("robustness_reply", "reply lost from the log"))):
            ax = axes[r][c]; rows = res["worlds"][world][key]["rows"]
            for s, st in (("A", "o--"), ("B", "s--"), ("C", "o-")):
                ax.plot([x["p_missing"] for x in rows], [100 * x[s]["top1"] for x in rows], st, color=SYSTEM_COLOR[s], label=SYSTEM_LABEL[s])
            ax.set_ylim(30, 101)
            if r == 0:
                ax.set_title(label, loc="left", fontsize=9.5)
            if c == 0:
                ax.set_ylabel(f"{world.upper()}: top-1 %")
            if r == 1:
                ax.set_xlabel("share of cases affected")
    axes[0][0].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("Robustness: only losing the reply hurts. The other two are flat because no class depends on those fields.", weight="bold", x=.01, ha="left")
    fig.tight_layout()
    return fig


def _forest(ax, rows, title):
    for k, (label, mean, low, high) in enumerate(rows):
        color = GREEN if low > 0 else RED if high < 0 else GREY
        ax.plot([100 * low, 100 * high], [k, k], color=color, lw=2.5); ax.plot([100 * mean], [k], "o", color=color)
    ax.axvline(0, color="k", lw=1); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlabel("difference to the frozen agent, points (bars: 95% interval)"); ax.set_title(title, loc="left", fontsize=9.5); ax.grid(axis="y", alpha=0)


def learning_effect(res):
    lc = res["worlds"]["test"]["learning_curve"]["learner_minus_frozen"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.2), sharey=True)
    for ax, (m, name) in zip(axes, (("good", "good outcome"), ("top1", "top-1 diagnosis"), ("resolution", "resolution"))):
        _forest(ax, [(SYSTEM_LABEL.get(k, k.replace("learner", "L")), v[m]["mean"], v[m]["low"], v[m]["high"]) for k, v in lc.items()], name)
    fig.suptitle("Does learning help? (TEST, paired against a frozen copy). Green: clearly better; red: clearly worse; grey: not distinguishable from zero.", weight="bold", x=.01, ha="left")
    fig.tight_layout()
    return fig


def learning_curves(res):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), sharey=True)
    for ax, world in zip(axes, ("dev", "test")):
        lc = res["worlds"][world]["learning_curve"]
        for name, color in (("frozen", GREY), ("learner", GREEN), ("learner+memory", PURPLE), ("learner+feedback", RED)):
            if name in lc["curve"]:
                ax.plot([r["from"] + lc["window"] / 2 for r in lc["curve"][name]], [100 * r["good"] for r in lc["curve"][name]], "o-", color=color, label=name, ms=3.5)
        ax.set_title(world.upper(), loc="left"); ax.set_xlabel("case number (windows of 100, mean of 5 streams)")
    axes[0].set_ylabel("good outcome %"); axes[1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Learning curves: the learner does not pull ahead of a frozen copy", weight="bold", x=.01, ha="left")
    fig.tight_layout()
    return fig


def drift(res):
    dr = res["drift"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
    for name, color in (("frozen", GREY), ("learner", GREEN), ("learner+feedback", RED)):
        axes[0].plot([r["from"] + dr["window"] / 2 for r in dr["curve"][name]], [100 * r["good"] for r in dr["curve"][name]], "o-", color=color, label=name, ms=3.5)
    axes[0].axvline(dr["at"], color="k", ls=":"); axes[0].text(dr["at"] + 8, 87.5, "the world changes\n(DEV becomes TEST)", fontsize=8)
    axes[0].set_xlabel("case number"); axes[0].set_ylabel("good outcome %"); axes[0].legend(loc="lower left", fontsize=8)
    axes[0].set_title("Every agent drops; none wins it back within 600 cases", loc="left")
    rows = [(f"{k}: {m}", v[m]["mean"], v[m]["low"], v[m]["high"]) for k, v in dr["after_minus_frozen"].items() for m in ("good", "top1", "resolution")]
    _forest(axes[1], rows, "After the change, against frozen")
    fig.tight_layout()
    return fig


def novelty(res):
    fig, ax = plt.subplots(figsize=(6.5, 3))
    for j, (world, color) in enumerate((("dev", "#9bb7d4"), ("test", BLUE))):
        n = res["worlds"][world]["novelty"]
        ax.bar([k + (j - .5) * .35 for k in range(2)], [100 * n["false_alarm"], 100 * n["detection"]], .35, color=color, label=world.upper())
    ax.set_xticks(range(2)); ax.set_xticklabels(["false alarms on ordinary cases", "detection of injected novelty"]); ax.set_ylabel("%"); ax.legend()
    ax.set_title("Knowing what it does not know. TEST false alarms are the held-out codes.", loc="left", fontsize=9, weight="bold")
    fig.tight_layout()
    return fig
