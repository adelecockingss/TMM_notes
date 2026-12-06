# TMM Coursework Q6(c): Monte Carlo runs, sensitivity analysis and the RSET estimate
# Run: python q6c_rset.py        (~3-5 min; needs data/ from q6a_network.py)
#   1. base case: 300 replications at central maximal occupancy -> evacuation curve with spread band
#   2. queues at the busiest doors / stairs, edge utilisation drawn on the plans, exit usage split
#   3. sensitivity: occupancy (central vs upper), route choice, pre-movement, door flow, blocked exits,
#      upper floors evacuating at the same time
#   4. RSET = t_det + t_alarm + t_pre + t_trav (BS 7974 / PD 7974-6), distribution and 95th percentile
#   5. hand calculation (PD 7974-6 hydraulic method) as a sanity check
#
# WHERE THE CODE COMES FROM: [NEW] written for this coursework with AI help (Claude);
# the simulation itself is q6b_evacuation_abm.py.

# %% Imports
import time
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

from q6b_evacuation_abm import load_network, Params, simulate, Agent, PX_PER_M, node_capacity

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
DATA = HERE / "data"
SEED0 = 20261206                      # base seed; replication k uses SEED0 + k (recorded in the CSVs)
TGRID = np.arange(0, 601, 1.0)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                                                         "#e87ba4", "#008300", "#6250d6", "#e34948")
INK, INK2 = "#0b0b0b", "#52514e"

G = load_network()


# %% Upper floors (2nd-4th) evacuating through the zone-14 stair well at the same time (scenario only)
# [NEW] GUESS: each tower floor ~ 165 m2 of offices -> ~30 people at 6 m2/p; 3 floors = 90 people. All
# assumed to use stair well 14 (glass tower lost) - a deliberately pessimistic scenario. They walk down
# 3 storeys (3 x 10 m of stair) and merge with first-floor occupants at the stair-well door F_X_SW.
def with_upper_floors(G0):
    G1 = G0.copy()
    a = G0.nodes["F_SW"]
    G1.add_node("F_UPPER", kind="room", floor="FF", x_px=a["x_px"], y_px=a["y_px"] - 1,
                bx0=a["x_px"], bx1=a["x_px"] + 1, by0=a["y_px"] - 1, by1=a["y_px"], occ_central=90, occ_upper=90)
    G1.add_node("F_UP_ST", kind="junction", floor="FF", x_px=a["x_px"], y_px=a["y_px"] - 1)
    G1.add_edge("F_UPPER", "F_UP_ST", kind="room", length_m=0.5)
    G1.add_edge("F_UP_ST", "F_SW", kind="stair", length_m=30.0, width_m=1.1)
    return G1


# %% Run a scenario many times
# [NEW]
def run_scenario(name, P, n_rep, G0=G):
    t0 = time.time()
    rows, curves, qgrid, ecount, epeak, exits = [], [], {}, {}, {}, []
    for k in range(n_rep):
        seed = SEED0 + k
        df, sim = simulate(G0, P, seed)
        t = np.sort(df.t_exit.values)
        curves.append(np.searchsorted(t, TGRID, side="right"))
        rows.append(dict(scenario=name, rep=k, seed=seed, N=len(df), t_last=t[-1],
                         t_95=np.percentile(t, 95), t_50=np.median(t),
                         pre_99=np.percentile(df.t_pre, 99), pre_max=df.t_pre.max(),
                         mean_delay=df.delay.mean(), max_delay=df.delay.max(),
                         t_last_UG=df.loc[df.floor == "UG", "t_exit"].max(),
                         t_last_FF=df.loc[df.floor == "FF", "t_exit"].max()))
        for n, log in sim.qlog.items():
            a = np.array(log)
            idx = np.searchsorted(a[:, 0], TGRID, side="right") - 1
            qgrid.setdefault(n, []).append(a[idx, 1])
        for e in sim.ecount:
            ecount[e] = ecount.get(e, 0) + sim.ecount[e] / n_rep
            epeak[e] = epeak.get(e, 0) + sim.epeak[e] / n_rep
        exits.append(df.groupby(["exit", "floor"]).size().rename("n").reset_index().assign(rep=k))
    res = pd.DataFrame(rows)
    print(f"  {name:<34s} n={n_rep:3d}  N={res.N.iloc[0]:4d}  t_last median {res.t_last.median():6.1f} s  "
          f"95th pct {res.t_last.quantile(.95):6.1f} s  ({time.time() - t0:.0f} s)")
    return dict(res=res, curves=np.array(curves), q={n: np.array(v) for n, v in qgrid.items()},
                ecount=ecount, epeak=epeak, exits=pd.concat(exits))


# %% 1. Scenarios
# [NEW] Base = central maximal occupancy (every room full to its furnished capacity), shortest route,
# pre-movement 1st/99th percentiles 30 s / 120 s, door flow 1.32 p/(m s).
SCEN = [
    ("Base (central occupancy)", Params(), 300, G),
    ("Upper occupancy (ADB factors)", Params(occupancy="upper"), 100, G),
    ("Route: 50% head for main entrance", Params(route="familiar"), 100, G),
    ("Route: queue-aware (quickest)", Params(route="quickest"), 100, G),
    ("Pre-movement fast (30-90 s)", Params(pre_p1=30, pre_p99=90), 100, G),
    ("Pre-movement slow (60-300 s)", Params(pre_p1=60, pre_p99=300), 100, G),
    ("Pre-movement independent (no room corr.)", Params(pre_room_corr=0.0), 100, G),
    ("Door flow x0.75 (1.0 p/m/s)", Params(door_flow_scale=0.75), 100, G),
    ("Door flow x1.4 (1.85 p/m/s, Seyfried)", Params(door_flow_scale=1.4), 100, G),
    ("Blocked: zone-16 north exit F_X_W16", Params(blocked=("F_X_W16",)), 100, G),
    ("Blocked: zone-12 north exit F_X_E12N", Params(blocked=("F_X_E12N",)), 100, G),
    ("Blocked: main entrance U_X_MAIN", Params(blocked=("U_X_MAIN",)), 100, G),
    ("+90 people from floors 2-4 via stair 14", Params(), 100, with_upper_floors(G)),
    ("Worst credible: upper occ. + F_X_W16 blocked", Params(occupancy="upper", blocked=("F_X_W16",)), 100, G),
]
print("Monte Carlo runs:")
OUT = {name: run_scenario(name, P, n, G0) for name, P, n, G0 in SCEN}
allres = pd.concat([o["res"] for o in OUT.values()])
allres.to_csv(DATA / "mc_runs.csv", index=False)
base = OUT["Base (central occupancy)"]
upper = OUT["Upper occupancy (ADB factors)"]


# %% 2. Evacuation curves with spread band
# [NEW]
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), sharey=False)
for ax, (o, nm, col) in zip(axs, [(base, "central occupancy", BLUE), (upper, "upper occupancy", ORANGE)]):
    c = o["curves"]
    N = o["res"].N.iloc[0]
    lo, med, hi = np.percentile(c, [5, 50, 95], axis=0)
    ax.fill_between(TGRID, lo, hi, color=col, alpha=0.25, lw=0, label="5-95% of replications")
    ax.plot(TGRID, med, color=col, lw=2, label="median")
    ax.axhline(N, color=INK2, lw=0.8, ls=":")
    tl = o["res"].t_last
    ax.axvline(tl.median(), color=INK, lw=1, ls="--")
    ax.axvline(tl.quantile(.95), color=RED, lw=1, ls="--")
    ax.text(tl.median() + 3, N * 0.3, f"median last out\n{tl.median():.0f} s", fontsize=8, color=INK)
    ax.text(tl.quantile(.95) + 3, N * 0.1, f"95th pct\n{tl.quantile(.95):.0f} s", fontsize=8, color=RED)
    ax.set(xlim=(0, max(300, tl.max() + 20)), xlabel="time after the fire alarm (s)",
           ylabel="persons at a final exit", title=f"Evacuation curve, {nm} (N = {N}, {len(tl)} runs)")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "q6c_evacuation_curves.png", dpi=180)
plt.close(fig)


# %% 3. Queues at the busiest doors / stairs
# [NEW]
peak = {n: np.percentile(q.max(axis=1), 50) for n, q in base["q"].items()}
busiest = sorted(peak, key=lambda n: -peak[n])[:6]
fig, ax = plt.subplots(figsize=(9, 4.6))
cols = [BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED]
for n, col in zip(busiest, cols):
    q = base["q"][n]
    lo, med, hi = np.percentile(q, [10, 50, 90], axis=0)
    ax.fill_between(TGRID, lo, hi, color=col, alpha=0.15, lw=0)
    ax.plot(TGRID, med, color=col, lw=2, label=f"{n} (cap {node_capacity(G, n, Params()):.2f} p/s)")
ax.set(xlim=(0, 220), xlabel="time after the fire alarm (s)", ylabel="persons queuing (median, 10-90% band)",
       title="Queues at the six busiest flow-limited nodes (base case)")
ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(FIG / "q6c_queues.png", dpi=180)
plt.close(fig)


# %% 4. Edge utilisation drawn on the plans
# [NEW] line width ~ mean number of people using the edge; colour = mean peak density (persons/m^2)
plan = np.asarray(Image.open(HERE / "floor_plan_rotated.png").convert("RGB"))
CROP = {"UG": (120, 245, 520, 432), "FF": (620, 455, 1010, 842)}
cmap = plt.get_cmap("Blues")
fig, AX = plt.subplot_mosaic([["UG", "UG"], ["FF", "BAR"]], figsize=(13, 13),
                             gridspec_kw=dict(height_ratios=[0.62, 1], width_ratios=[1.15, 0.85]))
axs = [AX["UG"], AX["FF"]]
pk_max = max(max(base["epeak"].values()), 1.5)
for ax, fl, ttl in zip(axs, ["UG", "FF"], ["Upper ground (reception)", "First floor"]):
    x0, y0, x1, y1 = CROP[fl]
    ax.imshow(plan[y0:y1, x0:x1], extent=(x0, x1, y1, y0), alpha=0.35)
    for e, cnt in base["ecount"].items():
        u, v = e
        if G.nodes[u]["floor"] != fl or G.nodes[v]["floor"] != fl or cnt < 0.5:
            continue
        pu, pv = G.nodes[u], G.nodes[v]
        ax.plot([pu["x_px"], pv["x_px"]], [pu["y_px"], pv["y_px"]], lw=0.6 + cnt / 18,
                color=cmap(0.3 + 0.7 * min(base["epeak"][e] / pk_max, 1)), solid_capstyle="round", zorder=3)
        if cnt >= 40 and G.edges[e]["kind"] in ("corridor", "lobby", "stair", "external"):
            ax.text((pu["x_px"] + pv["x_px"]) / 2, (pu["y_px"] + pv["y_px"]) / 2, f"{cnt:.0f}", fontsize=6.5,
                    color=INK, ha="center", va="center", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
    ex = base["exits"].groupby("exit").n.sum() / len(base["res"])
    for n in G:
        a = G.nodes[n]
        if a["floor"] == fl and a["kind"] == "exit":
            ax.scatter(a["x_px"], a["y_px"], marker="D", s=60, color=AQUA, edgecolor="white", zorder=6)
            ax.annotate(f"{n[2:]}: {ex.get(n, 0):.0f}", (a["x_px"], a["y_px"]), xytext=(4, 4),
                        textcoords="offset points", fontsize=7, color=INK, fontweight="bold", zorder=7)
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(ttl, loc="left", fontsize=10)
sm = plt.cm.ScalarMappable(cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list(
    "b", [cmap(0.3), cmap(1.0)]), norm=plt.Normalize(0, pk_max))
cb = fig.colorbar(sm, ax=AX["UG"], shrink=0.8, pad=0.01)
exm_b = (base["exits"].groupby(["exit", "floor"]).n.sum() / len(base["res"])).unstack(fill_value=0)
exm_b = exm_b.loc[exm_b.sum(axis=1).sort_values().index]
AX["BAR"].barh(exm_b.index, exm_b.get("UG", 0), color=BLUE, label="from upper-ground rooms")
AX["BAR"].barh(exm_b.index, exm_b.get("FF", 0), left=exm_b.get("UG", 0), color=ORANGE, label="from first-floor rooms")
for i, v in enumerate(exm_b.sum(axis=1)):
    AX["BAR"].text(v + 1, i, f"{v:.0f}", va="center", fontsize=8, color=INK)
AX["BAR"].set(xlabel="mean persons per run", title="Exit usage (base case)")
AX["BAR"].legend(fontsize=8, frameon=False, loc="lower right")
cb.set_label("mean peak density on edge (persons/m$^2$)")
fig.suptitle("Edge utilisation, base case: line width ~ people using the edge (numbers on busy edges); "
             "exits labelled with mean users", x=0.01, ha="left", fontsize=10)
fig.savefig(FIG / "q6c_edge_utilisation.png", dpi=180, bbox_inches="tight")
plt.close(fig)


# %% 5. Exit usage split
# [NEW]
names = ["Base (central occupancy)", "Route: 50% head for main entrance", "Route: queue-aware (quickest)",
         "Upper occupancy (ADB factors)"]
exits_all = sorted(G.nodes[n]["id"] for n in G if G.nodes[n]["kind"] == "exit")
fig, ax = plt.subplots(figsize=(10, 4.6))
wbar = 0.2
for j, (nm, col) in enumerate(zip(names, [BLUE, ORANGE, AQUA, VIOLET])):
    o = OUT[nm]
    m = o["exits"].groupby("exit").n.sum() / len(o["res"])
    ax.bar(np.arange(len(exits_all)) + (j - 1.5) * wbar, [m.get(x, 0) for x in exits_all], width=wbar * 0.92,
           color=col, label=nm)
ax.set_xticks(np.arange(len(exits_all)), exits_all, rotation=0, fontsize=8)
ax.set(ylabel="mean persons using exit", title="Exit usage split by route-choice rule and occupancy")
ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(FIG / "q6c_exit_usage.png", dpi=180)
plt.close(fig)
ex_tab = pd.concat([(OUT[nm]["exits"].groupby("exit").n.sum() / len(OUT[nm]["res"])).rename(nm) for nm in names],
                   axis=1).round(1)
ex_tab.to_csv(DATA / "exit_usage.csv")


# %% 6. Sensitivity: box plots of total evacuation time
# [NEW]
fig, ax = plt.subplots(figsize=(10, 6))
order = [s[0] for s in SCEN]
data = [OUT[nm]["res"].t_last.values for nm in order]
bp = ax.boxplot(data, vert=False, widths=0.6, patch_artist=True, showfliers=True,
                flierprops=dict(marker=".", ms=3, color=INK2), medianprops=dict(color=INK, lw=1.5))
for i, b in enumerate(bp["boxes"]):
    b.set(facecolor=BLUE if i == 0 else "#cfe0f5", edgecolor=INK2)
ax.axvline(np.median(data[0]), color=BLUE, ls="--", lw=1)
ax.set_yticks(range(1, len(order) + 1), order, fontsize=8)
ax.invert_yaxis()
ax.set(xlabel="time from alarm until the last person is out (s)",
       title="Sensitivity of the total evacuation time (dashed = base median)")
for i, d in enumerate(data):
    ax.text(1.01, 1 - (i + 0.5) / len(data), f"{np.median(d):.0f} / {np.percentile(d, 95):.0f}", va="center",
            fontsize=8, color=INK, transform=ax.transAxes)
ax.text(1.01, 1.01, "median / 95th pct (s)", transform=ax.transAxes, ha="left", fontsize=7, color=INK2)
fig.tight_layout()
fig.savefig(FIG / "q6c_sensitivity.png", dpi=180)
plt.close(fig)
sens = allres.groupby("scenario", sort=False).agg(
    N=("N", "first"), runs=("rep", "size"), t_last_median=("t_last", "median"),
    t_last_p95=("t_last", lambda x: x.quantile(.95)), t95_median=("t_95", "median"),
    pre99_median=("pre_99", "median"), mean_delay=("mean_delay", "mean"), max_delay=("max_delay", "median"),
    t_last_UG=("t_last_UG", "median"), t_last_FF=("t_last_FF", "median")).round(1)
sens = sens.loc[order]
sens.to_csv(DATA / "sensitivity_summary.csv")
print("\n", sens.to_string())


# %% 7. RSET and the hand calculation
# [NEW] BS 7974 / PD 7974-6:  RSET = dt_det + dt_a + dt_pre + dt_trav.
# The brief starts the clock when the alarm sounds, so dt_det + dt_a = 0 for the headline answer; we also
# show a full-timeline version with 60 s for detection + alarm (GUESS for an L-category automatic system).
r = base["res"]
DET = 60.0
t_trav = r.t_last - r.pre_99                     # movement phase after the 99th-percentile starter
# Hand calculation (PD 7974-6 two cases), central occupancy:
P = Params()
nodes = pd.read_csv(DATA / "nodes.csv")
rooms = nodes[nodes.kind == "room"]
td = pd.read_csv(DATA / "travel_distances.csv").set_index("id")
pre1, pre99 = P.pre_p1, P.pre_p99
#  (a) low-density case: last person starts at the 99th percentile and walks the longest route freely
walk = td.max_travel_to_final_exit_m.max() / 1.34
rset_a = pre99 + walk
#  (b) flow-controlled case: queue forms early, last person leaves after N/c through the critical door
crit = []
for _, rr in rooms.iterrows():                       # each room's own doors
    doors = [d for d in G.neighbors(rr.id)]
    c = sum(node_capacity(G, d, P) or 0 for d in doors)
    if c == 0:                                       # lobby "rooms" open straight onto circulation
        continue
    crit.append((rr.occ_central / c, rr.id, rr.occ_central, c))
crit.sort(reverse=True)
rset_b_room = pre1 + crit[0][0] + 10 / 1.34          # + a short walk to the door
#  (c) whole-building hydraulic: everyone through all final exits at full capacity
cap_exits = sum(node_capacity(G, n, P) for n in G if G.nodes[n]["kind"] == "exit")
N = rooms.occ_central.sum()
rset_c = pre1 + N / cap_exits + walk
# (d) the exit that the base runs load most heavily, with its simulated share of people
exm = base["exits"].groupby("exit").n.sum() / len(r)
tq = {x: exm[x] / node_capacity(G, x, P) for x in exm.index}
xq = max(tq, key=tq.get)
rset_d = pre1 + tq[xq] + walk
hand = pd.DataFrame([
    ("(a) low density: t_pre,99 + longest free walk", rset_a),
    (f"(b) worst room door: {crit[0][1]} {crit[0][2]} p / {crit[0][3]:.2f} p/s + t_pre,1", rset_b_room),
    (f"(c) whole floor plate: {N} p / {cap_exits:.1f} p/s all exits + walk + t_pre,1", rset_c),
    (f"(d) busiest final exit {xq}: {exm[xq]:.0f} p / {node_capacity(G, xq, P):.2f} p/s + walk + t_pre,1", rset_d),
], columns=["hand calculation", "RSET_s"]).round(1)
hand.to_csv(DATA / "hand_calculation.csv", index=False)
print("\nhand calculations:\n", hand.to_string(index=False))
print("room door loading (N / door capacity, s):", [(c[1], round(c[0], 1)) for c in crit[:5]])

summary = pd.DataFrame({
    "quantity": ["RSET from alarm (median)", "RSET from alarm (95th pct)", "RSET from alarm (max of runs)",
                 "  of which pre-movement 99th pct (median)", "  movement after 99th pct starter (median)",
                 "time for 95% of occupants (median)", "RSET incl. 60 s detection+alarm (95th pct)",
                 "Upper occupancy: RSET from alarm (95th pct)",
                 "Worst credible scenario: RSET from alarm (95th pct)"],
    "seconds": [r.t_last.median(), r.t_last.quantile(.95), r.t_last.max(), r.pre_99.median(), t_trav.median(),
                r.t_95.median(), DET + r.t_last.quantile(.95), upper["res"].t_last.quantile(.95),
                OUT["Worst credible: upper occ. + F_X_W16 blocked"]["res"].t_last.quantile(.95)]}).round(1)
summary.to_csv(DATA / "rset_summary.csv", index=False)
print("\n", summary.to_string(index=False))

fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
ax = axs[0]
bins = np.arange(100, 400, 5)
ax.hist(r.t_last, bins=bins, color=BLUE, alpha=0.8, label=f"central occupancy ({len(r)} runs)")
ax.hist(upper["res"].t_last, bins=bins, color=ORANGE, alpha=0.6, label=f"upper occupancy ({len(upper['res'])} runs)")
for v, lab, col in [(r.t_last.quantile(.95), "95th pct (central)", BLUE),
                    (upper["res"].t_last.quantile(.95), "95th pct (upper)", ORANGE)]:
    ax.axvline(v, color=col, ls="--", lw=1.2)
    ax.text(v + 2, ax.get_ylim()[1] * 0.9, f"{lab}\n{v:.0f} s", fontsize=7, color=INK)
for (lab, v), mk in zip(hand.values, ["v", "^", "s", "D"]):
    ax.scatter(v, 1, marker=mk, s=40, color=INK, zorder=5)
ax.text(0.01, 0.97, "black markers on the axis: hand calcs (a)-(d)", transform=ax.transAxes, fontsize=7,
        va="top", color=INK2)
ax.set(xlabel="RSET from alarm = time until last person is out (s)", ylabel="replications",
       title="Distribution of RSET (from the alarm)")
ax.legend(fontsize=8, frameon=False, loc="center right")
# components bar
ax = axs[1]
comp = [("detection + alarm\n(excluded by brief)", 0, DET, "#cfcfcf"),
        ("pre-movement\n(99th pct)", DET, r.pre_99.median(), YELLOW),
        ("travel + queuing\n(after 99th pct starter)", DET + r.pre_99.median(), t_trav.quantile(.95), BLUE)]
for i, (lab, left, wdt, col) in enumerate(comp):
    ax.barh(0, wdt, left=left, color=col, edgecolor="white", height=0.35)
    ax.text(left + wdt / 2, 0, lab, ha="center", va="center", fontsize=7.5, color=INK)
tot = DET + r.pre_99.median() + t_trav.quantile(.95)
ax.text(tot + 3, 0, f"{tot:.0f} s", va="center", fontsize=9, color=INK)
ax.set(xlim=(0, tot + 60), ylim=(-0.6, 0.6), yticks=[], xlabel="seconds from start of fire (detection) to last person out",
       title="RSET components, base case (median pre-movement\n+ 95th pct movement)")
fig.tight_layout()
fig.savefig(FIG / "q6c_rset.png", dpi=180)
plt.close(fig)
print("\nfigures saved to", FIG)
