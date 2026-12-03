# TMM Coursework Q2(c): test gtfs_graph.py on small made-up timetables
# Run from this folder: python test_gtfs_graph.py
# Each test writes a tiny GTFS feed to a temporary folder, runs the importer on it, and
# compares the result with an answer worked out by hand. Nothing is left on disk afterwards.

# %% Imports and helpers
import datetime as dt
import tempfile
from pathlib import Path
import pandas as pd
import gtfs_graph as gg

DAY = dt.date(2026, 12, 9)                      # a Wednesday
KIND = {gg.TRAVEL: "travel", gg.TRANSFER: "transfer", gg.WALK: "walk"}
results = []


def make_feed(root, stops, stop_times, services=None, calendar_dates=()):
    """Write a minimal GTFS feed.

    stops:      [(stop_id, lat, lon, parent_station or "")]
    stop_times: [(trip_id, seq, stop_id, arrival, departure, pickup_type, drop_off_type)]
                (times "HH:MM"; pickup/drop-off "" means allowed)
    services:   {trip_id: service_id}; by default every trip runs on weekdays ("WK")
    """
    root = Path(root)
    trips = sorted({r[0] for r in stop_times})
    services = services or {}
    (root / "stops.txt").write_text("stop_id,stop_name,stop_lat,stop_lon,parent_station\n" +
                                    "".join(f"{s},Stop {s},{la},{lo},{p}\n" for s, la, lo, p in stops))
    (root / "routes.txt").write_text("route_id,route_short_name,route_long_name,route_type\n"
                                     "R,X,,3\n")
    (root / "trips.txt").write_text("route_id,service_id,trip_id\n" +
                                    "".join(f"R,{services.get(t, 'WK')},{t}\n" for t in trips))
    (root / "calendar.txt").write_text(
        "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
        "WK,1,1,1,1,1,0,0,20260101,20271231\n"
        "WE,0,0,0,0,0,1,1,20260101,20271231\n"
        "TU,0,1,0,0,0,0,0,20260101,20271231\n")
    if calendar_dates:
        (root / "calendar_dates.txt").write_text(
            "service_id,date,exception_type\n" + "".join(f"{s},{d},{e}\n" for s, d, e in calendar_dates))
    (root / "stop_times.txt").write_text(
        "trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type\n" +
        "".join(f"{t},{a}:00,{d}:00,{s},{q},{pu},{do}\n" for t, q, s, a, d, pu, do in stop_times))


def st(trip, seq, stop, arr, dep=None, pickup="", dropoff=""):
    """One stop_times row; departure defaults to arrival (the Q2(a) assumption)."""
    return (trip, seq, stop, arr, dep or arr, pickup, dropoff)


def run(stops, stop_times, build=None, **feed_kw):
    """Make the feed, load it for DAY, build the graph. Returns (calls, G, edges as readable set)."""
    with tempfile.TemporaryDirectory() as tmp:
        make_feed(tmp, stops, stop_times, **feed_kw)
        calls = gg.load_calls(tmp, DAY)
    G = gg.build_graph(calls, **(build or {}))
    name = lambda v: f"{calls.trip_id[v]}@{calls.stop_id[v]}"
    edges = {(name(i), name(j), round(float(w), 6), KIND[k])
             for i, j, w, k in zip(G["src"], G["dst"], G["w"], G["kind"])}
    return calls, G, edges


def arrival(calls, G, origin, dest, t0):
    """Arrival time 'HH:MM' of the shortest-path journey, or None."""
    p = gg.journey(calls, G, origin, dest, gg.to_minutes(pd.Series([t0]))[0])
    return None if p is None else gg.hm(calls.t[p[-1]])


def check(test, description, got, expected):
    ok = got == expected
    results.append((test, description, ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {description}")
    if not ok:
        print(f"         expected: {expected}\n         got:      {got}")


# Stops on a line of longitude; 0.001 degrees of latitude is about 110 m
def stop(s, north_m=0.0, parent=""):
    return (s, 51.45 + north_m / 110_574, -2.60, parent)


FIG1_STOPS = [stop(s, 1000 * i) for i, s in enumerate("ABCDEFG")]
FIG1 = [st("Trip3", 1, "F", "08:55"), st("Trip3", 2, "B", "09:10"), st("Trip3", 3, "G", "09:25"),
        st("Trip1", 1, "A", "09:00"), st("Trip1", 2, "B", "09:15"), st("Trip1", 3, "C", "09:30"),
        st("Trip2", 1, "D", "09:05"), st("Trip2", 2, "B", "09:20"), st("Trip2", 3, "E", "09:35")]
FIG1_TRAVEL = {("Trip3@F", "Trip3@B", 15, "travel"), ("Trip3@B", "Trip3@G", 15, "travel"),
               ("Trip1@A", "Trip1@B", 15, "travel"), ("Trip1@B", "Trip1@C", 15, "travel"),
               ("Trip2@D", "Trip2@B", 15, "travel"), ("Trip2@B", "Trip2@E", 15, "travel")}


# %% Test 1: Figure 1 of Q2(a)
print("Test 1: Figure 1 timetable (initial network, no transfer time)")
calls, G, E = run(FIG1_STOPS, FIG1)
check(1, "9 nodes, one per scheduled call", G["n"], 9)
check(1, "node tuple (s, t, r, k) for Trip1 at B is (B, 09:15, Trip1, 2)",
      [(r.stop_id, gg.hm(r.t), r.trip_id, int(r.k)) for _, r in calls.iterrows()
       if r.trip_id == "Trip1" and r.stop_id == "B"], [("B", "09:15", "Trip1", 2)])
check(1, "edges are exactly those in Figure 1", E, FIG1_TRAVEL | {
    ("Trip3@B", "Trip1@B", 5, "transfer"), ("Trip1@B", "Trip2@B", 5, "transfer"),
    ("Trip3@B", "Trip2@B", 10, "transfer")})
check(1, "no transfer Trip1 -> Trip3 (Trip3 has already left B)",
      any(e[0] == "Trip1@B" and e[1] == "Trip3@B" for e in E), False)
check(1, "journey A -> E from 09:00 arrives 09:35 (35 min)", arrival(calls, G, "A", "E", "09:00:00"), "09:35")
p = gg.journey(calls, G, "A", "E", 540)
check(1, "journey has 2 legs: Trip1 then Trip2", list(dict.fromkeys(calls.trip_id[p])), ["Trip1", "Trip2"])


# %% Test 2: minimum transfer time tau_s
print("\nTest 2: minimum transfer time")
calls, G, E = run(FIG1_STOPS, FIG1, build=dict(tau=5))
check(2, "tau = 5 min: all three transfers kept (5 >= 5)",
      {e for e in E if e[3] == "transfer"},
      {("Trip3@B", "Trip1@B", 5, "transfer"), ("Trip1@B", "Trip2@B", 5, "transfer"),
       ("Trip3@B", "Trip2@B", 10, "transfer")})
calls, G, E = run(FIG1_STOPS, FIG1, build=dict(tau=6))
check(2, "tau = 6 min: only the 10 min transfer Trip3 -> Trip2 is left",
      {e for e in E if e[3] == "transfer"}, {("Trip3@B", "Trip2@B", 10, "transfer")})
check(2, "tau = 6 min: travel edges unchanged", {e for e in E if e[3] == "travel"}, FIG1_TRAVEL)
check(2, "tau = 6 min: A -> E is no longer possible", arrival(calls, G, "A", "E", "09:00:00"), None)
check(2, "tau = 6 min: F -> E still possible via the 10 min transfer, arrives 09:35",
      arrival(calls, G, "F", "E", "08:50:00"), "09:35")
calls, G, E = run(FIG1_STOPS, FIG1, build=dict(tau=0, tau_by_stop={"B": 6}))
check(2, "tau_s set for stop B only (6 min) gives the same result",
      {e for e in E if e[3] == "transfer"}, {("Trip3@B", "Trip2@B", 10, "transfer")})


# %% Test 3: walking between nearby stops (the example from Q2(a): 300 m, 1.25 m/s, +2 min)
print("\nTest 3: walking between stops 300 m apart (t_walk = 4 min, tau_ij = 2 min)")
WALK_STOPS = [stop("O", -5000), stop("P", 0), stop("Q", 300), stop("R", 5000)]
WALK_TT = [st("X", 1, "O", "08:50"), st("X", 2, "P", "09:00"),       # arrive P 09:00
           st("Y", 1, "Q", "09:06"), st("Y", 2, "R", "09:20"),       # leaves Q 6 min later
           st("Z", 1, "Q", "09:05"), st("Z", 2, "R", "09:15")]       # leaves Q 5 min later
walk = dict(walk=True, d_max=400, v_walk=1.25, tau_walk=2)
calls, G, E = run(WALK_STOPS, WALK_TT, build=walk)
check(3, "walking edge X@P -> Y@Q exists (6 min available >= 4 + 2)",
      {e[:2] for e in E if e[3] == "walk"} >= {("X@P", "Y@Q")}, True)
check(3, "no walking edge X@P -> Z@Q (5 min available < 6)",
      ("X@P", "Z@Q") in {e[:2] for e in E if e[3] == "walk"}, False)
check(3, "walking edge weight = t_j - t_i = 6 min (walking + waiting)",
      [e[2] for e in E if e[:2] == ("X@P", "Y@Q")], [6])
check(3, "journey O -> R from 08:50 with walking arrives 09:20",
      arrival(calls, G, "O", "R", "08:50:00"), "09:20")
calls, G, E = run(WALK_STOPS, WALK_TT)
check(3, "without walking edges, O -> R is impossible", arrival(calls, G, "O", "R", "08:50:00"), None)
calls, G, E = run(WALK_STOPS, WALK_TT, build=dict(walk, d_max=250))
check(3, "d_max = 250 m: stops 300 m apart get no walking edge",
      sum(e[3] == "walk" for e in E), 0)


# %% Test 4: only trips running on the chosen day
print("\nTest 4: weekday vs weekend services (test day is a Wednesday)")
calls, G, E = run(FIG1_STOPS[:2], [st("Weekday", 1, "A", "09:00"), st("Weekday", 2, "B", "09:10"),
                                   st("Weekend", 1, "A", "10:00"), st("Weekend", 2, "B", "10:10")],
                  services={"Weekend": "WE"})
check(4, "only the weekday trip is loaded", sorted(calls.trip_id.unique()), ["Weekday"])


# %% Test 5: calendar_dates.txt exceptions
print("\nTest 5: calendar_dates.txt exceptions on the test day")
calls, G, E = run(FIG1_STOPS[:2],
                  [st("Cancelled", 1, "A", "09:00"), st("Cancelled", 2, "B", "09:10"),
                   st("Extra", 1, "A", "11:00"), st("Extra", 2, "B", "11:10")],
                  services={"Cancelled": "WK", "Extra": "SPECIAL"},
                  calendar_dates=[("WK", "20261209", 2), ("SPECIAL", "20261209", 1)])
check(5, "weekday trip removed for the day (exception 2), extra trip added (exception 1)",
      sorted(calls.trip_id.unique()), ["Extra"])


# %% Test 6: times after midnight
print("\nTest 6: calls after 24:00:00 belong to the next day")
calls, G, E = run(FIG1_STOPS[:3], [st("Late", 1, "A", "23:40"), st("Late", 2, "B", "23:55"),
                                   st("Late", 3, "C", "24:30"),
                                   st("Yesterday", 1, "A", "24:20"), st("Yesterday", 2, "B", "24:35")],
                  services={"Yesterday": "TU"})
check(6, "the 24:30 call is dropped; 23:40 and 23:55 are kept",
      [(r.trip_id, r.stop_id) for _, r in calls.iterrows()], [("Late", "A"), ("Late", "B")])
check(6, "Tuesday's trip running at 00:20-00:35 on Wednesday is NOT included (limitation)",
      "Yesterday" in set(calls.trip_id), False)


# %% Test 7: pick-up and drop-off restrictions
print("\nTest 7: transfers only where passengers may get off and get on")
PD_STOPS = [stop("A", 0), stop("B", 1000), stop("C", 2000), stop("D", 3000)]
for label, m_drop, n_pick, expect in [("both allowed", "", "", True),
                                      ("trip M is set-down not allowed at B", "1", "", False),
                                      ("trip N is pick-up not allowed at B", "", "1", False)]:
    calls, G, E = run(PD_STOPS, [st("M", 1, "A", "09:00"), st("M", 2, "B", "09:10", dropoff=m_drop),
                                 st("M", 3, "C", "09:20"),
                                 st("N", 1, "B", "09:15", pickup=n_pick), st("N", 2, "D", "09:30")])
    check(7, f"{label}: transfer M@B -> N@B {'exists' if expect else 'absent'}",
          ("M@B", "N@B") in {e[:2] for e in E}, expect)


# %% Test 8: no journey possible
print("\nTest 8: when there is no journey")
calls, G, E = run(PD_STOPS, [st("T1", 1, "A", "09:00"), st("T1", 2, "B", "09:10"),
                             st("T2", 1, "C", "09:00"), st("T2", 2, "D", "09:10")])
check(8, "trips that never meet: A -> D gives no journey", arrival(calls, G, "A", "D", "08:00:00"), None)
check(8, "leaving after the last departure: A -> B gives no journey",
      arrival(calls, G, "A", "B", "09:01:00"), None)
check(8, "a stop that isn't served: A -> Z gives no journey", arrival(calls, G, "A", "Z", "08:00:00"), None)


# %% Test 9: platforms of one station count as the same stop
print("\nTest 9: platforms with a parent station")
ST_STOPS = [stop("A", 0), stop("P1", 1000, "STN"), stop("P2", 1010, "STN"), stop("C", 2000)]
ST_TT = [st("In", 1, "A", "09:00"), st("In", 2, "P1", "09:10"),
         st("Out", 1, "P2", "09:15"), st("Out", 2, "C", "09:30")]
calls, G, E = run(ST_STOPS, ST_TT)
check(9, "arrive platform 1, leave platform 2: transfer edge exists (same station)",
      ("In@P1", "Out@P2") in {e[:2] for e in E}, True)
with tempfile.TemporaryDirectory() as tmp:
    make_feed(tmp, ST_STOPS, ST_TT)
    calls = gg.load_calls(tmp, DAY, use_parent=False)
G = gg.build_graph(calls)
check(9, "use_parent=False: no transfer between different platforms",
      int((G["kind"] == gg.TRANSFER).sum()), 0)


# %% Test 10: the max_wait limit
print("\nTest 10: longest allowed wait for a transfer (max_wait)")
MW_TT = [st("First", 1, "A", "09:00"), st("First", 2, "B", "09:10"),
         st("Later", 1, "B", "10:20"), st("Later", 2, "C", "10:30")]           # 70 min wait at B
calls, G, E = run(FIG1_STOPS[:3], MW_TT)
check(10, "70 min wait with the default max_wait = 60: no transfer, no journey A -> C",
      arrival(calls, G, "A", "C", "09:00:00"), None)
calls, G, E = run(FIG1_STOPS[:3], MW_TT, build=dict(max_wait=90))
check(10, "max_wait = 90: transfer exists, A -> C arrives 10:30",
      arrival(calls, G, "A", "C", "09:00:00"), "10:30")


# %% Test 11: arrival time different from departure time (dwell)
print("\nTest 11: a vehicle that waits at a stop (arrival 09:10, departure 09:15)")
calls, G, E = run(FIG1_STOPS[:4], [st("Dwell", 1, "A", "09:00"), st("Dwell", 2, "B", "09:10", "09:15"),
                                   st("Dwell", 3, "C", "09:25"),
                                   st("Quick", 1, "B", "09:12"), st("Quick", 2, "D", "09:30")])
check(11, "travel edge A -> B -> C weights include the 5 min dwell at B (15, 10)",
      sorted(e[2] for e in E if e[3] == "travel" and e[0].startswith("Dwell")), [10, 15])
check(11, "change to 'Quick' at 09:12 is MISSED: node time is the 09:15 departure (limitation)",
      ("Dwell@B", "Quick@B") in {e[:2] for e in E}, False)


# %% Test 12: the earliest arrival over many legs
print("\nTest 12: a direct slow trip vs. a faster journey with two changes")
calls, G, E = run([stop(s, 1000 * i) for i, s in enumerate("ABCDE")],
                  [st("Slow", 1, "A", "09:00"), st("Slow", 2, "E", "11:00"),
                   st("L1", 1, "A", "09:05"), st("L1", 2, "B", "09:20"),
                   st("L2", 1, "B", "09:25"), st("L2", 2, "C", "09:40"),
                   st("L3", 1, "C", "09:45"), st("L3", 2, "E", "10:00")])
p = gg.journey(calls, G, "A", "E", 540)
check(12, "earliest arrival is 10:00 using 3 legs (not 11:00 direct)",
      (gg.hm(calls.t[p[-1]]), list(dict.fromkeys(calls.trip_id[p]))), ("10:00", ["L1", "L2", "L3"]))
check(12, "the journey time is the sum of the path's edge weights (5 wait + 55 = 60 min)",
      round(5 + sum(float(G["w"][(G["src"] == a) & (G["dst"] == b)][0]) for a, b in zip(p[:-1], p[1:]))),
      60)


# %% Summary
passed = sum(ok for *_, ok in results)
print(f"\n{passed} of {len(results)} checks passed")
