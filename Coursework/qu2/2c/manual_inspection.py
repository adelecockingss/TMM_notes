# TMM Coursework Q2(c): manual inspection of the graph built from a real GTFS feed
# Run from this folder:  python manual_inspection.py BODS
#                        python manual_inspection.py "National Rail"
#                        python manual_inspection.py NSW
# For one real trip and one real stop it prints what the code built next to the matching
# rows of the original GTFS files, and saves it all to manual_inspection_<feed>.txt.
# The original rows are read with Python's plain csv reader, NOT with gtfs_graph.py,
# so the two sides are independent.
#   Check 1 - nodes of one trip       vs  its rows in stop_times.txt
#   Check 2 - travel edges of the trip vs  time differences worked out from those rows
#   Check 3 - transfer edges out of one arrival at a busy stop
#                                     vs  every departure listed at that stop in stop_times.txt

# %% Imports and settings
import csv
import sys
from pathlib import Path
import numpy as np
import gtfs_graph as gg
from build_graphs import build_feed, FEEDS, GTFS, DAY

FEED = sys.argv[1] if len(sys.argv) > 1 else "BODS"
EXAMPLES = {  # feed: (route of the trip to inspect, name of the stop to inspect)
    "BODS": ("X39", "Temple Meads"),
    "National Rail": ("GW", "BRISTOL TEMPLE MEADS"),
    "NSW": ("T1", "Central Station"),
}
ROUTE, STOP_NAME = EXAMPLES[FEED]
START = 9 * 60                       # look at things happening from 09:00
MAX_WAIT = 60                        # as used by build_graph
folder = GTFS / FEEDS[FEED][0]
out_lines = []


def say(text=""):
    print(text)
    out_lines.append(text)


def minutes(hms):
    h, m, s = (int(x) for x in hms.split(":"))
    return h * 60 + m + s / 60


def raw_rows(name):
    """Rows of one original GTFS file as dicts (plain csv, no pandas)."""
    with open(folder / name, encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


# %% Build the graph with the code being checked
say(f"MANUAL INSPECTION: {FEED} ({folder.name}), day {DAY}")
calls, G = build_feed(FEED)
say(f"graph: {G['n']:,} nodes, {len(G['src']):,} edges\n")

# the trip: first trip of ROUTE starting at or after 09:00
starts = calls[(calls.route_short_name == ROUTE) & calls.is_first & (calls.t >= START)]
if starts.empty:   # e.g. National Rail has no short names: fall back to the long name
    starts = calls[(calls.route_long_name.astype(str).str.contains(ROUTE)) & calls.is_first
                   & (calls.t >= START)]
trip = starts.sort_values("t").trip_id.iloc[0]

# the arrival: first call arriving at STOP_NAME at or after 09:00 where passengers can get off
at_stop = calls[calls.stop_name.str.contains(STOP_NAME, case=False, na=False) & ~calls.is_first
                & (calls.drop_off_type != "1") & (calls.t >= START)]
a = at_stop.sort_values("t").index[0]
a_trip, a_time, a_key = calls.trip_id[a], calls.t[a], calls.stop_key[a]

# %% Read the original files directly
stop_ids = {r["stop_id"] for r in raw_rows("stops.txt")
            if r["stop_id"] == a_key or r.get("parent_station") == a_key}
trip_info = {r["trip_id"]: r for r in raw_rows("trips.txt")}
route_name = {r["route_id"]: r.get("route_short_name") or r.get("route_long_name")
              for r in raw_rows("routes.txt")}
running = gg.services_on(folder, DAY)           # checked separately by the made-up tests

trip_rows, stop_rows, last_seq = [], [], {}
for r in raw_rows("stop_times.txt"):            # one pass over the whole file
    seq = int(r["stop_sequence"])
    last_seq[r["trip_id"]] = max(seq, last_seq.get(r["trip_id"], seq))
    if r["trip_id"] == trip:
        trip_rows.append(r)
    if r["stop_id"] in stop_ids:
        stop_rows.append(r)
trip_rows.sort(key=lambda r: int(r["stop_sequence"]))

# %% Check 1: the trip's nodes vs its rows in stop_times.txt
nodes = calls[calls.trip_id == trip]
say("=" * 100)
say(f"CHECK 1 - nodes of trip {trip} (route {ROUTE})")
say("left: rows of stop_times.txt | right: nodes v = (s, t, r, k) built by the code")
say(f"{'seq':>4} {'stop_id':<14} {'arrive':>8} {'depart':>8} | {'k':>3} {'s (stop)':<14} "
    f"{'t':>6} {'(HH:MM)':>7}  match?")
graph_by_stop = {(row.stop_id, row.arrival_time): row for _, row in nodes.iterrows()}
n_match = n_shown = 0
for pos, r in enumerate(trip_rows, start=1):
    node = graph_by_stop.get((r["stop_id"], r["arrival_time"]))
    expected_t = minutes(r["arrival_time"] if pos == len(trip_rows) else r["departure_time"])
    left = f"{r['stop_sequence']:>4} {r['stop_id']:<14} {r['arrival_time']:>8} {r['departure_time']:>8}"
    if node is None:
        say(f"{left} | {'(not in graph: outside the area or after midnight)'}")
        continue
    ok = int(node.k) == pos and abs(node.t - expected_t) < 1e-9
    n_match += ok; n_shown += 1
    say(f"{left} | {int(node.k):>3} {node.stop_key:<14} {node.t:>6.0f} {gg.hm(node.t):>7}  "
        f"{'yes' if ok else 'NO'}")
say(f"-> {n_match} of {n_shown} nodes match their stop_times.txt row "
    f"(k = position in the trip, t = departure time, arrival time at the last stop)")

# %% Check 2: the trip's travel edges vs time differences from the same rows
say("\n" + "=" * 100)
say(f"CHECK 2 - travel edges of trip {trip}")
say("left: time difference worked out from stop_times.txt | right: edge built by the code")
ids = nodes.index.to_numpy()
sel = np.isin(G["src"], ids) & (G["kind"] == gg.TRAVEL)
edge_w = {(calls.stop_id[i], calls.stop_id[j]): w for i, j, w in zip(G["src"][sel], G["dst"][sel], G["w"][sel])}
n_match = 0
for pos in range(1, len(trip_rows)):
    r1, r2 = trip_rows[pos - 1], trip_rows[pos]
    t1 = minutes(r1["departure_time"])
    t2 = minutes(r2["arrival_time"] if pos + 1 == len(trip_rows) else r2["departure_time"])
    w = edge_w.get((r1["stop_id"], r2["stop_id"]))
    ok = w is not None and abs(w - (t2 - t1)) < 1e-9
    n_match += ok
    say(f"  {r1['stop_id']:<14} -> {r2['stop_id']:<14} file: {t2 - t1:>5.1f} min | "
        f"graph: {'-' if w is None else f'{w:.1f} min':>9}  {'yes' if ok else 'NO / not in graph'}")
say(f"-> {n_match} of {len(trip_rows) - 1} travel edges match (graph has {sel.sum()} for this trip)")

# %% Check 3: transfer edges out of one arrival vs every departure at that stop in the file
say("\n" + "=" * 100)
say(f"CHECK 3 - transfers out of {calls.stop_name[a]} (stop {a_key}): trip {a_trip} arrives "
    f"{gg.hm(a_time)}")
say(f"left: every call at this stop in stop_times.txt between {gg.hm(a_time)} and "
    f"{gg.hm(a_time + MAX_WAIT)}, with the rules applied by hand | right: is there an edge?")
sel = (G["src"] == a) & (G["kind"] == gg.TRANSFER)
in_graph = {(calls.trip_id[j], round(calls.t[j], 6)) for j in G["dst"][sel]}
say(f"{'trip':<44} {'route':<12} {'departs':>8} {'runs?':>6} {'board?':>7} {'onward?':>8} "
    f"{'expected':>9} | {'graph':>5}  match?")
n_match = n_rows = n_other = other_ok = 0
for r in sorted(stop_rows, key=lambda r: r["departure_time"]):
    t = minutes(r["departure_time"])
    if not (a_time <= t <= a_time + MAX_WAIT) or r["trip_id"] == a_trip:
        continue
    info = trip_info.get(r["trip_id"], {})
    runs = info.get("service_id") in running
    board = (r.get("pickup_type") or "0") != "1"
    onward = int(r["stop_sequence"]) != last_seq[r["trip_id"]]
    expected = runs and board and onward
    got = (r["trip_id"], round(t, 6)) in in_graph
    n_rows += 1; n_match += expected == got
    if not runs:                                 # other days' trips: counted, not listed
        n_other += 1; other_ok += expected == got
        continue
    say(f"{r['trip_id'][:44]:<44} {str(route_name.get(info.get('route_id')))[:12]:<12} "
        f"{r['departure_time']:>8} {'yes' if runs else 'no':>6} {'yes' if board else 'no':>7} "
        f"{'yes' if onward else 'no':>8} {'edge' if expected else 'none':>9} | "
        f"{'edge' if got else 'none':>5}  {'yes' if expected == got else 'NO'}")
say(f"   (+ {n_other} more calls in the file by trips that do not run on {DAY}: "
    f"{other_ok} of {n_other} correctly have no edge)")
say(f"-> {n_match} of {n_rows} calls agree: an edge exists exactly when the trip runs that day, "
    f"passengers may board, and it continues onward ({sel.sum()} transfer edges in the graph)")

# %% Save
outfile = Path(__file__).resolve().parent / f"manual_inspection_{FEED.replace(' ', '_')}.txt"
outfile.write_text("\n".join(out_lines), encoding="utf-8")
print(f"\nsaved to {outfile.name}")
