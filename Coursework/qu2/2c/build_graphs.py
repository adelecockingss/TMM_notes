# TMM Coursework Q2(c): build the Q2(a) network for each of the three GTFS feeds
# Run from this folder: python build_graphs.py        (about 2 minutes)
# The feeds are read from ../GTFS. Other scripts (e.g. part d) can reuse build_feed().

# %% Imports and settings
from pathlib import Path
import datetime as dt
import time
import gtfs_graph as gg

GTFS = Path(__file__).resolve().parent.parent / "GTFS"
DAY = dt.date(2026, 12, 9)            # a Wednesday covered by all three feeds

FEEDS = {
    # name: (folder, bounding box (lat_min, lat_max, lon_min, lon_max) or None for everything)
    "BODS":          ("BODSitm_south_west_gtfs", (51.25, 51.65, -3.05, -2.25)),     # Bristol & Bath
    "National Rail": ("NationalRail__mdb-3716-202612030120", None),                 # all of GB
    "NSW":           ("NSW_Sydney_mdb-2449-202612030206", (-34.20, -33.40, 150.55, 151.40)),  # Sydney
}


def build_feed(name, day=DAY, tau=0.0, use_transfers_txt=True, max_wait=60.0, walk=False):
    """Load one feed's calls on `day` and build its network.

    tau: minimum transfer time at every stop (0 = the initial network of Q2(a));
    use_transfers_txt: take tau_s from the feed's transfers.txt where it has one;
    walk: add walking transfer edges between nearby stops.
    Returns (calls, G).
    """
    folder, bbox = FEEDS[name]
    feed = GTFS / folder
    calls = gg.load_calls(feed, day, bbox=bbox)
    tau_s = gg.min_transfer_times(feed) if use_transfers_txt else {}
    G = gg.build_graph(calls, tau=tau, tau_by_stop=tau_s, max_wait=max_wait, walk=walk)
    return calls, G


# %% Build each network and report its size
if __name__ == "__main__":
    for name in FEEDS:
        tic = time.time()
        calls, G = build_feed(name)
        n_edges = {kind: int((G["kind"] == code).sum())
                   for kind, code in [("travel", gg.TRAVEL), ("transfer", gg.TRANSFER),
                                      ("walk", gg.WALK)]}
        print(f"{name}: {G['n']:,} nodes (calls) from {calls.trip_id.nunique():,} trips at "
              f"{calls.stop_key.nunique():,} stops; edges {n_edges}  ({time.time() - tic:.0f} s)")
