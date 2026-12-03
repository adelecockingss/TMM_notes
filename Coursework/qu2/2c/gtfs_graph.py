# TMM Coursework Q2(c): import a GTFS feed and convert it to the weighted directed
# time-expanded network described in Q2(a).
#
# Q2(a) definitions implemented here:
#   node      v_i = (s_i, t_i, r_i, k_i)   one scheduled call: stop, time, trip, position in trip
#   travel    v_i -> v_j  if  r_i = r_j,  k_j = k_i + 1,  t_j >= t_i
#   transfer  v_i -> v_j  if  s_i = s_j,  r_i != r_j,  t_j - t_i >= tau_s   (tau_s = 0 initially)
#   walking   v_i -> v_j  if  s_i != s_j, r_i != r_j,  d(s_i, s_j) <= d_max,
#                             t_j - t_i >= t_walk + tau_ij,  t_walk = d(s_i, s_j) / v_walk
#   weight    w_ij = t_j - t_i  (minutes)
#   journey   virtual source S -> departures from the origin at or after t0 (weight t_i - t0),
#             calls at the destination -> virtual destination D (weight 0), Dijkstra from S to D
#
# Choices needed to apply Q2(a) to real GTFS data (all are function arguments):
#   * one day only: trips running on `day` (calendar.txt + calendar_dates.txt), calls 00:00-23:59
#   * Q2(a) assumes arrival = departure, so each call has one time t_i: the departure time,
#     or the arrival time at the last stop of a trip
#   * s_i is the station (GTFS parent_station) if the stop has one, so changing platform within
#     a station counts as the same stop (use_parent=False uses the individual stop instead)
#   * transfers start where passengers may get off and end where they may get on
#     (GTFS drop_off_type / pickup_type not equal to 1)
#   * transfers wait at most max_wait minutes, which keeps the number of edges manageable
#   * an optional bounding box restricts the network to one area
#
# Storage: nodes are the rows of a pandas DataFrame (node id = row number) and edges are numpy
# arrays, converted to a scipy sparse matrix for Dijkstra. This scales to millions of edges,
# which networkx does not (Lab 2 used scipy.sparse.csgraph for the same reason).

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

DAY_END = 24 * 60                 # minutes; GTFS times from 24:00:00 belong to the next day
TRAVEL, TRANSFER, WALK = 0, 1, 2  # edge kinds


# ----------------------------------------------------------------------------- reading GTFS
def read(feed, name, **kw):
    """One GTFS file as a table of strings (None if the feed doesn't include it)."""
    f = Path(feed) / name
    return pd.read_csv(f, dtype=str, encoding="utf-8-sig", **kw) if f.exists() else None


def to_minutes(hms):
    """GTFS 'H:MM:SS' strings -> minutes after midnight."""
    p = hms.str.split(":", expand=True).astype(float)
    return p[0] * 60 + p[1] + p[2] / 60


def services_on(feed, day):
    """service_ids that run on `day` (a datetime.date).

    calendar.txt gives a weekly pattern between two dates; calendar_dates.txt then adds
    (exception_type 1) or removes (exception_type 2) single dates.
    """
    d, weekday = day.strftime("%Y%m%d"), day.strftime("%A").lower()
    on = set()
    cal = read(feed, "calendar.txt")
    if cal is not None:
        runs = (cal[weekday] == "1") & (cal.start_date <= d) & (cal.end_date >= d)
        on = set(cal.loc[runs, "service_id"])
    cd = read(feed, "calendar_dates.txt")
    if cd is not None:
        cd = cd[cd.date == d]
        on |= set(cd.loc[cd.exception_type == "1", "service_id"])
        on -= set(cd.loc[cd.exception_type == "2", "service_id"])
    return on


def load_stops(feed, use_parent=True):
    """stops.txt with coordinates as numbers and stop_key = the s_i used in the graph."""
    stops = read(feed, "stops.txt")
    stops[["stop_lat", "stop_lon"]] = stops[["stop_lat", "stop_lon"]].astype(float)
    parent = stops.get("parent_station", pd.Series(np.nan, index=stops.index)).replace("", np.nan)
    stops["stop_key"] = parent.fillna(stops.stop_id) if use_parent else stops.stop_id
    return stops


def load_calls(feed, day, bbox=None, use_parent=True, chunksize=5_000_000):
    """Every scheduled call on `day`, one row per call. Each row becomes one node v_i.

    bbox = (lat_min, lat_max, lon_min, lon_max) keeps only calls at stops inside the box.
    Columns used by the graph: stop_key (s_i), t (t_i), trip_id (r_i), k (k_i).
    """
    # trips running on the day, with their route
    trips = read(feed, "trips.txt", usecols=["route_id", "service_id", "trip_id"])
    trips = trips[trips.service_id.isin(services_on(feed, day))]
    routes = read(feed, "routes.txt")
    routes = routes[[c for c in ("route_id", "route_short_name", "route_long_name", "route_type")
                     if c in routes]]
    trips = trips.merge(routes, on="route_id", how="left")
    running = set(trips.trip_id)

    # stop_times.txt can be gigabytes: read it in chunks, keeping only the running trips
    wanted = {"trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence",
              "pickup_type", "drop_off_type"}
    parts = [ch[ch.trip_id.isin(running)]
             for ch in pd.read_csv(Path(feed) / "stop_times.txt", dtype=str, encoding="utf-8-sig",
                                   usecols=lambda c: c in wanted, chunksize=chunksize)]
    calls = pd.concat(parts, ignore_index=True)
    for c in ("pickup_type", "drop_off_type"):   # blank or missing means "allowed" (0)
        calls[c] = calls[c].fillna("0").replace("", "0") if c in calls else "0"

    # k_i: position of the call within its trip, 1, 2, 3, ... in stop_sequence order
    calls["stop_sequence"] = calls.stop_sequence.astype(int)
    calls = calls.sort_values(["trip_id", "stop_sequence"], ignore_index=True)
    calls["k"] = calls.groupby("trip_id").cumcount() + 1
    n_calls = calls.groupby("trip_id").k.transform("max")
    calls["is_first"], calls["is_last"] = calls.k == 1, calls.k == n_calls

    # t_i: one time per call (Q2(a) assumes arrival = departure). Use the departure time,
    # except at a trip's last stop, where only the arrival time means anything.
    arr = to_minutes(calls.arrival_time.fillna(calls.departure_time))
    dep = to_minutes(calls.departure_time.fillna(calls.arrival_time))
    calls["t"] = np.where(calls.is_last, arr, dep)

    # s_i and the trip's route
    stops = load_stops(feed, use_parent)
    calls = calls.merge(stops[["stop_id", "stop_key", "stop_name", "stop_lat", "stop_lon"]],
                        on="stop_id", how="left")
    calls = calls.merge(trips.drop(columns="service_id"), on="trip_id", how="left")

    # only the specified day, 00:00-23:59, and optionally only one area
    calls = calls[calls.t < DAY_END]
    if bbox is not None:
        la0, la1, lo0, lo1 = bbox
        calls = calls[calls.stop_lat.between(la0, la1) & calls.stop_lon.between(lo0, lo1)]
    return calls.reset_index(drop=True)


def min_transfer_times(feed, use_parent=True):
    """tau_s per stop from transfers.txt (transfer_type 2 = minimum time, same stop), in minutes.

    Only some feeds include this (National Rail does); others return an empty dict.
    """
    tr = read(feed, "transfers.txt")
    if tr is None or "min_transfer_time" not in tr:
        return {}
    tr = tr[(tr.transfer_type == "2") & (tr.from_stop_id == tr.to_stop_id)
            & tr.min_transfer_time.notna()]
    stops = load_stops(feed, use_parent)
    key = dict(zip(stops.stop_id, stops.stop_key))
    tr = tr.assign(stop_key=tr.from_stop_id.map(key).fillna(tr.from_stop_id),
                   tau=tr.min_transfer_time.astype(float) / 60)
    return tr.groupby("stop_key").tau.max().to_dict()


# ----------------------------------------------------------------------------- building edges
def _later_calls(i, lo, hi, keys, order):
    """Pairs (i, j): for each source i, every call j in `order` whose key lies in [lo_i, hi_i].

    `order` holds call ids sorted by (stop, time) and `keys` their sort keys, so each window
    is one contiguous slice found by binary search.
    """
    start = np.searchsorted(keys, lo, side="left")
    count = np.maximum(np.searchsorted(keys, hi, side="right") - start, 0)
    src = np.repeat(i, count)
    offset = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    return src, order[np.repeat(start, count) + offset]


def build_graph(calls, tau=0.0, tau_by_stop=None, max_wait=60.0,
                walk=False, d_max=400.0, v_walk=1.25, tau_walk=2.0):
    """Edges of the Q2(a) network for the calls (nodes) from load_calls().

    tau          minimum transfer time tau_s at every stop, minutes (0 = the initial network)
    tau_by_stop  {stop_key: tau_s} for stops with their own value, e.g. min_transfer_times()
    max_wait     longest wait allowed for a transfer, minutes
    walk         also add walking transfers between different stops up to d_max metres apart,
                 at v_walk m/s, plus tau_walk minutes to change vehicles (tau_ij)
    Returns {"src", "dst", "w", "kind", "n"}: edge arrays (w in minutes) and the node count.
    """
    t = calls.t.to_numpy()
    trip = pd.factorize(calls.trip_id)[0]
    stop_codes, stop_names = pd.factorize(calls.stop_key)
    k = calls.k.to_numpy()
    src, dst, kind = [], [], []

    # travel edges: r_i = r_j and k_j = k_i + 1 (calls are sorted by trip, then k)
    i = np.arange(len(calls) - 1)
    ok = (trip[i] == trip[i + 1]) & (k[i + 1] == k[i] + 1)
    src.append(i[ok]); dst.append(i[ok] + 1); kind.append(np.full(ok.sum(), TRAVEL))

    # a passenger can change from a call they arrived on and may get off at,
    # to a call they can continue from and may get on at
    get_off = np.flatnonzero(~calls.is_first.to_numpy() & (calls.drop_off_type != "1").to_numpy())
    get_on = np.flatnonzero(~calls.is_last.to_numpy() & (calls.pickup_type != "1").to_numpy())

    # boarding calls sorted by stop then time: key = stop * BIG + t (BIG > minutes in a day)
    BIG = 10_000.0
    order = get_on[np.lexsort((t[get_on], stop_codes[get_on]))]
    keys = stop_codes[order] * BIG + t[order]

    # transfer edges: s_i = s_j, r_i != r_j, tau_s <= t_j - t_i <= max_wait
    taus = np.full(len(calls), float(tau))
    if tau_by_stop:
        taus = calls.stop_key.map(tau_by_stop).fillna(tau).to_numpy()
    a = get_off
    base = stop_codes[a] * BIG + t[a]
    i, j = _later_calls(a, base + taus[a], base + max_wait, keys, order)
    keep = trip[i] != trip[j]
    src.append(i[keep]); dst.append(j[keep]); kind.append(np.full(keep.sum(), TRANSFER))

    # walking edges: s_i != s_j, d <= d_max, t_walk + tau_ij <= t_j - t_i <= max_wait
    if walk:
        st = calls.drop_duplicates("stop_key")
        code = stop_names.get_indexer(st.stop_key)
        lat0 = np.radians(st.stop_lat.mean())
        xy = np.c_[st.stop_lon * 111_320 * np.cos(lat0), st.stop_lat * 110_574]   # metres
        pairs = cKDTree(xy).query_pairs(d_max, output_type="ndarray")
        pairs = np.vstack([pairs, pairs[:, ::-1]])                                 # both ways
        d = np.hypot(*(xy[pairs[:, 0]] - xy[pairs[:, 1]]).T)
        near = pd.DataFrame({"s": code[pairs[:, 0]], "s2": code[pairs[:, 1]],
                             "t_walk": d / v_walk / 60})
        # one row per (call we can get off at, nearby stop)
        x = pd.DataFrame({"i": a, "s": stop_codes[a]}).merge(near, on="s")
        ii, s2, tw = x.i.to_numpy(), x.s2.to_numpy(), x.t_walk.to_numpy()
        base = s2 * BIG + t[ii]
        i, j = _later_calls(ii, base + tw + tau_walk, base + max_wait, keys, order)
        keep = trip[i] != trip[j]
        src.append(i[keep]); dst.append(j[keep]); kind.append(np.full(keep.sum(), WALK))

    src, dst = np.concatenate(src), np.concatenate(dst)
    return dict(src=src, dst=dst, w=t[dst] - t[src],
                kind=np.concatenate(kind).astype(np.int8), n=len(calls))


# ----------------------------------------------------------------------------- journey search
def journey(calls, G, origin, dest, t0):
    """Shortest path from virtual source S to virtual destination D, as in Q2(a).

    origin, dest: stop_key values; t0: earliest departure, minutes after midnight.
    Returns the node ids on the path (S and D removed), or None if there is no journey.
    """
    n, t = G["n"], calls.t.to_numpy()
    S, D = n, n + 1
    starts = np.flatnonzero((calls.stop_key == origin).to_numpy() & (t >= t0)
                            & ~calls.is_last.to_numpy() & (calls.pickup_type != "1").to_numpy())
    ends = np.flatnonzero((calls.stop_key == dest).to_numpy() & ~calls.is_first.to_numpy())
    if len(starts) == 0 or len(ends) == 0:
        return None
    src = np.concatenate([G["src"], np.full(len(starts), S), ends])
    dst = np.concatenate([G["dst"], starts, np.full(len(ends), D)])
    w = np.concatenate([G["w"], t[starts] - t0, np.zeros(len(ends))])
    # scipy treats a stored weight of 0 as "no edge", so every weight gets a tiny extra amount
    # (this also prefers paths with fewer edges when two arrive at the same time)
    A = coo_matrix((w + 1e-6, (src, dst)), shape=(n + 2, n + 2)).tocsr()
    dist, pred = dijkstra(A, indices=S, return_predecessors=True)
    if np.isinf(dist[D]):
        return None
    path, v = [], pred[D]
    while v != S:
        path.append(v)
        v = pred[v]
    return path[::-1]


def legs(calls, path):
    """A node path as one line per leg (a run of calls on the same trip)."""
    c = calls.iloc[path]
    out = []
    for _, leg in c.groupby((c.trip_id != c.trip_id.shift()).cumsum(), sort=False):
        a, b = leg.iloc[0], leg.iloc[-1]
        route = a.get("route_short_name")
        route = route if isinstance(route, str) else a.get("route_long_name")
        out.append(f"{hm(a.t)} {a.stop_name}  ->  {hm(b.t)} {b.stop_name}  "
                   f"[route {route}, trip {a.trip_id}]")
    return out


def hm(m):
    """Minutes after midnight -> 'HH:MM'."""
    m = int(round(m))
    return f"{m // 60:02d}:{m % 60:02d}"
