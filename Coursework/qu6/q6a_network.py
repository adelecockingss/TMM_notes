# TMM Coursework Q6(a): evacuation-route network of the Ada Lovelace Building
# (upper ground = reception level, and first floor)
# Run cell-by-cell or: python q6a_network.py
#   1. rotates the scanned Estates "Fire Zones Master" drawing (it is upside down) and crops each floor
#   2. works out the drawing scale (pixels per metre) from the 1:500 @ A3 scale bar information
#   3. defines the network by hand: nodes = rooms / junctions / doors / stairs / final exits, picked as
#      pixel coordinates on the rotated scan; edges = corridors, room-to-door walks, stairs
#   4. estimates maximal occupancy of every start node (room) from seat counts or floor-space factors
#   5. gives every edge its length, width, type and flow limit; every door its capacity
#   6. saves data/nodes.csv, data/edges.csv, data/nodes_<floor>.csv and draws the network over the plan
#
# WHERE THE CODE COMES FROM - every block is tagged:
#   [LAB 4]  ideas/parameters from the microscopic-modelling lab (Weidmann fundamental diagram, door flows)
#   [NEW]    written for this coursework with AI help (Claude)
#
# Coordinate convention: (x, y) are PIXELS on floor_plan_rotated.png (x to the right, y DOWN).
# Nothing in this file is "measured on site": door widths in particular are GUESSES (one scan pixel
# is ~0.13 m, so a 0.9 m door is only ~7 px wide). Every guess carries the flag  guess=True.

# %% Imports and folders
# [NEW]
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
DATA = HERE / "data"; DATA.mkdir(exist_ok=True)

# Colours: fixed categorical order (one colour per node TYPE, never cycled)
KIND_COL = {"room": "#2a78d6", "door": "#eb6834", "junction": "#52514e",
            "stair": "#6250d6", "exit": "#1baf7a"}
KIND_LABEL = {"room": "room / start node", "door": "door (flow limit)", "junction": "junction",
              "stair": "stair head / foot", "exit": "final exit"}


# %% 1. Rotate the scan and crop the two floors
# [NEW] The drawing was scanned upside down, so rotate by 180 degrees.
raw = Image.open(HERE / "floor_plan_fire_zones.png").convert("RGB")
plan = raw.rotate(180)
plan.save(HERE / "floor_plan_rotated.png")

# Crop boxes (x0, y0, x1, y1) in rotated-pixel coordinates, picked by eye with a pixel grid.
CROP = {"UG": (120, 245, 520, 432),     # "UPPER GROUND FLOOR" (taken as the reception level)
        "FF": (620, 455, 1010, 842)}    # "FIRST FLOOR"
for fl, box in CROP.items():
    plan.crop(box).save(HERE / f"plan_{'upper_ground' if fl == 'UG' else 'first'}_floor.png")
plan_arr = np.asarray(plan)


# %% 2. Scale: pixels per metre
# [NEW] The sheet says "1:500 @ A3". Two independent checks of pixels-per-mm on paper:
#   (i)  the PNG carries 96 dpi metadata -> 96 / 25.4 = 3.78 px per paper-mm;
#        1617 px / 3.78 = 428 mm, i.e. the full A3 sheet (420 mm) plus a little scanner margin.
#   (ii) the drawn border runs from x ~ 40 to x ~ 1585 px = 1545 px; a standard A3 border with 5 mm
#        margins is 410 mm wide -> 1545 / 410 = 3.77 px per paper-mm.
# At 1:500 one metre is 2 mm on paper, so ~7.55 px per metre (one pixel ~ 0.13 m).
dpi = raw.info.get("dpi", (96, 96))[0]
px_per_mm_dpi = dpi / 25.4
px_per_mm_border = 1545 / 410
PX_PER_M = 2 * 0.5 * (px_per_mm_dpi + px_per_mm_border)     # mean of the two, x 2 mm per metre
print(f"scale: {px_per_mm_dpi:.3f} px/mm (dpi) vs {px_per_mm_border:.3f} px/mm (border) "
      f"-> {PX_PER_M:.2f} px per metre ({100 / PX_PER_M:.1f} cm per pixel)")
# Sanity check: the 4-storey office tower is 92 px wide -> 12.2 m = two ~5 m office rows + 2 m corridor.


def m(px):
    """Convert a pixel distance to metres."""
    return px / PX_PER_M


# %% 3. Occupancy rules (maximal occupancy of start nodes)
# [NEW] Two estimates per room:
#   central = the room full to its FURNISHED capacity: the published seat count where the university
#             lists it (SM1-SM4 central teaching spaces), otherwise the floor-space factor below;
#   upper   = Approved Document B Vol.2 (2019, Table D1) floor-space factors, the regulatory design
#             maximum - fixed-seat lecture theatres stay at their seat count (ADB: "number of fixed seats").
# Floor-space factors used (m^2 per person):
#   office 6 (ADB/BS 9999) central, 5 upper (BS 9999 allows ~5 for dense office layouts)
#   teaching room of unknown use 2.0 central (matches SM3/SM4: 81 m2 / 40 seats, 63 m2 / 32 seats)
#                                1.0 upper (ADB "committee/meeting/common room")
#   common room / seating area 2.0 central, 1.0 upper (ADB "common room, lounge")
OCC_RULES = {
    "lecture": None,                       # seat count + 1 lecturer, both estimates
    "teaching_listed": "seats",            # seat count + 1 central, ADB 1.0 m2/p upper
    "teaching": (2.0, 1.0),
    "common": (2.0, 1.0),
    "office": (6.0, 5.0),
}

# %% 4. NODES
# [NEW] (id, floor, kind, x_px, y_px, attributes)
#   room : start node at the room centroid; bbox = room outline in px (for area and spawn points)
#   door : internal door, flow limited (width w = clear width in m)
#   exit : final exit door (to open air), flow limited
#   stair: head or foot of a stair (head node carries the stair flow limit)
#   junction: corridor junction / route merge / lobby centre
G_ = "guess"
NODES = [
    # ---------------- UPPER GROUND FLOOR (reception level) ----------------
    ("U_R1", "UG", "room", 168, 294, dict(name="Teaching room R1 (zone 5)", bbox=(141, 266, 196, 323), use="teaching")),
    ("U_R2", "UG", "room", 168, 376, dict(name="Teaching room R2 (zone 5)", bbox=(141, 343, 196, 410), use="teaching")),
    ("U_OFFW", "UG", "room", 225, 365, dict(name="Offices W (zone 5)", bbox=(215, 342, 236, 388), use="office")),
    ("U_RECOFF", "UG", "room", 250, 303, dict(name="Reception office", bbox=(239, 287, 262, 320), use="office")),
    ("U_REC", "UG", "room", 280, 352, dict(name="Reception lobby (waiting)", bbox=(262, 334, 302, 368), use="lobby",
                                           occ=(5, 20))),
    ("U_FOY", "UG", "room", 388, 312, dict(name="Common room / foyer (zone 3)", bbox=(353, 286, 423, 340), use="common")),
    ("U_E1", "UG", "room", 466, 320, dict(name="Teaching room E1 (zone 4)", bbox=(428, 285, 506, 358), use="teaching")),
    ("U_E2", "UG", "room", 466, 388, dict(name="Teaching room E2 (zone 4)", bbox=(428, 363, 506, 412), use="teaching")),
    ("U_OFFS", "UG", "room", 388, 396, dict(name="3 offices S (zone 4)", bbox=(353, 379, 424, 412), use="office")),
    ("U_D_R1", "UG", "door", 188, 325, dict(w=0.9)),
    ("U_D_R2", "UG", "door", 188, 342, dict(w=0.9)),
    ("U_J_X", "UG", "junction", 206, 334, {}),
    ("U_J_LB", "UG", "door", 238, 333, dict(w=1.5)),          # cross-corridor door into reception lobby
    ("U_D_OFFW", "UG", "door", 237, 352, dict(w=0.9)),
    ("U_D_RECOFF", "UG", "door", 252, 322, dict(w=0.9)),
    ("U_J_REC", "UG", "junction", 265, 340, {}),
    ("U_ST_B", "UG", "stair", 278, 322, dict(w=1.5)),          # foot of main stair (up to first floor)
    ("U_D_EL", "UG", "door", 309, 338, dict(w=1.8)),          # double doors reception -> entrance lobby
    ("U_J_EL", "UG", "junction", 325, 343, {}),
    ("U_D_FOY", "UG", "door", 346, 328, dict(w=1.0)),
    ("U_D_EC", "UG", "door", 346, 352, dict(w=1.5)),          # doors entrance lobby -> east corridor
    ("U_J_E1", "UG", "junction", 365, 369, {}),
    ("U_J_E2", "UG", "junction", 390, 369, {}),
    ("U_J_E3", "UG", "junction", 418, 366, {}),
    ("U_D_OFFS", "UG", "door", 390, 378, dict(w=0.9)),
    ("U_D_E1", "UG", "door", 428, 352, dict(w=1.5)),
    ("U_D_E2", "UG", "door", 425, 374, dict(w=1.0)),
    ("U_X_MAIN", "UG", "exit", 324, 364, dict(w=1.8, name="Main entrance (University Walk)")),
    ("U_X_N", "UG", "exit", 391, 284, dict(w=1.2, name="North door from foyer")),
    ("U_X_SW", "UG", "exit", 206, 412, dict(w=1.0, name="South door, zone-5 corridor")),

    # ---------------- FIRST FLOOR ----------------
    ("F_SM1", "FF", "room", 680, 785, dict(name="SM1 lecture theatre (96 seats)", bbox=(634, 748, 727, 816),
                                           use="lecture", seats=96)),
    ("F_SM2", "FF", "room", 680, 699, dict(name="SM2 lecture theatre (76 seats)", bbox=(634, 671, 727, 727),
                                           use="lecture", seats=76)),
    ("F_SM3", "FF", "room", 970, 787, dict(name="SM3 teaching room (40 seats)", bbox=(942, 750, 999, 824),
                                           use="teaching_listed", seats=40)),
    ("F_SM4", "FF", "room", 968, 716, dict(name="SM4 teaching room (32 seats)", bbox=(939, 690, 998, 743),
                                           use="teaching_listed", seats=32)),
    ("F_R12C", "FF", "room", 892, 787, dict(name="Open study / lab R12c", bbox=(849, 750, 937, 824), use="teaching")),
    ("F_OFF12", "FF", "room", 851, 708, dict(name="Office (zone 12)", bbox=(842, 690, 861, 727), use="office")),
    ("F_STAFF", "FF", "room", 890, 703, dict(name="Staff / kitchen room", bbox=(866, 690, 916, 717), use="common_small")),
    ("F_LOB", "FF", "room", 812, 755, dict(name="First-floor seating area", bbox=(800, 732, 837, 773), use="common",
                                           occ=(20, None))),
    ("F_TW1", "FF", "room", 770, 562, dict(name="Tower room W1 (meeting?)", bbox=(754, 527, 787, 598), use="office_or_meeting")),
    ("F_TNE", "FF", "room", 810, 545, dict(name="Tower office NE", bbox=(800, 528, 821, 561), use="office")),
    ("F_TE12", "FF", "room", 810, 588, dict(name="Tower offices E1-E2", bbox=(801, 565, 821, 611), use="office")),
    ("F_TW2", "FF", "room", 770, 617, dict(name="Tower office W2", bbox=(754, 601, 787, 634), use="office")),
    ("F_TE34", "FF", "room", 810, 636, dict(name="Tower offices E3-E4", bbox=(801, 613, 821, 658), use="office")),
    ("F_TW34", "FF", "room", 770, 662, dict(name="Tower offices W3-W4", bbox=(754, 636, 787, 688), use="office")),
    # doors and junctions
    ("F_D_SM2a", "FF", "door", 730, 698, dict(w=1.5)),
    ("F_D_SM2b", "FF", "door", 728, 737, dict(w=1.5)),
    ("F_D_SM1", "FF", "door", 730, 757, dict(w=1.5)),
    ("F_D_SM1S", "FF", "door", 663, 817, dict(w=0.9)),        # SM1 rear/front door to an external stair (guess)
    ("F_J_W1", "FF", "junction", 740, 698, {}),
    ("F_J_W2", "FF", "junction", 740, 740, {}),
    ("F_J_W3", "FF", "junction", 740, 757, {}),
    ("F_D_L16", "FF", "door", 753, 742, dict(w=1.6)),         # double doors lobby -> zone 16 corridor
    ("F_J_LOB", "FF", "junction", 785, 742, {}),
    ("F_ST_T", "FF", "stair", 772, 728, dict(w=1.5)),         # head of main stair (down to reception)
    ("F_J_T5", "FF", "junction", 795, 722, {}),
    ("F_J_T4", "FF", "junction", 795, 682, {}),
    ("F_J_T3", "FF", "junction", 795, 640, {}),
    ("F_J_T2", "FF", "junction", 795, 600, {}),
    ("F_J_T1", "FF", "junction", 795, 566, {}),
    ("F_D_TNE", "FF", "door", 797, 562, dict(w=0.9)),
    ("F_D_TW1", "FF", "door", 787, 592, dict(w=0.9)),
    ("F_D_TE12", "FF", "door", 799, 590, dict(w=0.9)),
    ("F_D_TW2", "FF", "door", 787, 628, dict(w=0.9)),
    ("F_D_TE34", "FF", "door", 799, 640, dict(w=0.9)),
    ("F_D_TW34", "FF", "door", 787, 668, dict(w=0.9)),
    ("F_D_TW1a", "FF", "door", 750, 543, dict(w=1.5)),        # W1 double doors to the west terrace
    ("F_D_TW1b", "FF", "door", 750, 596, dict(w=1.5)),
    ("F_J_TER", "FF", "junction", 735, 570, {}),
    ("F_D_SW", "FF", "door", 804, 678, dict(w=1.0)),          # corridor -> stair well (zone 14)
    ("F_SW", "FF", "junction", 815, 668, {}),                   # landing inside the tower stair well (zone 14)
    ("F_D_L12", "FF", "door", 838, 739, dict(w=1.0)),         # the "single door" to SM3/SM4
    ("F_J_E1", "FF", "junction", 852, 742, {}),
    ("F_J_E2", "FF", "junction", 890, 742, {}),
    ("F_J_E3", "FF", "junction", 925, 742, {}),
    ("F_J_E4", "FF", "junction", 937, 744, {}),
    ("F_D_OFF12", "FF", "door", 852, 730, dict(w=0.9)),
    ("F_D_STAFF", "FF", "door", 890, 731, dict(w=0.9)),
    ("F_D_R12C", "FF", "door", 890, 750, dict(w=1.6)),
    ("F_D_SM4", "FF", "door", 938, 731, dict(w=1.0)),
    ("F_D_SM3", "FF", "door", 943, 751, dict(w=1.0)),
    ("F_X_SW", "FF", "exit", 841, 668, dict(w=1.0, name="Stair-well (zone 14) external door")),
    ("F_X_E12N", "FF", "exit", 925, 684, dict(w=1.6, name="Zone 12 north double door")),
    ("F_X_W16", "FF", "exit", 742, 685, dict(w=1.6, name="Zone 16 corridor north doors")),
    ("F_X_TER", "FF", "exit", 716, 569, dict(w=1.5, name="West terrace steps")),
    ("F_X_S", "FF", "exit", 705, 825, dict(w=1.0, name="SM1 external stair foot (south)")),
]

# %% 5. EDGES
# [NEW] (u, v, kind, width_m, extra).  Length = straight pixel distance / PX_PER_M unless given.
#   kind: room (walk from seat to door; in the simulation each agent uses its own spawn point),
#         corridor, lobby, landing (short link through a door frame / landing), stair, external.
# Stair lengths: storey height assumed 3.8 m (GUESS; lecture-theatre floors are tall), going 0.28 m /
# rise 0.17 m (pitch ~31 deg): slope length 3.8 / sin(31 deg) = 7.4 m + 2.5 m for the half landing ~ 10 m.
STAIR_MAIN_LEN = 3.8 / np.sin(np.radians(31)) + 2.5
EDGES = [
    # ---- upper ground ----
    ("U_R1", "U_D_R1", "room", None, {}), ("U_R2", "U_D_R2", "room", None, {}),
    ("U_D_R1", "U_J_X", "lobby", 1.8, {}), ("U_D_R2", "U_J_X", "lobby", 1.8, {}),
    ("U_J_X", "U_X_SW", "corridor", 2.2, {}),
    ("U_J_X", "U_J_LB", "corridor", 1.8, {}),
    ("U_J_LB", "U_J_REC", "lobby", 3.0, {}),
    ("U_OFFW", "U_D_OFFW", "room", None, {}), ("U_D_OFFW", "U_J_REC", "lobby", 3.0, {}),
    ("U_RECOFF", "U_D_RECOFF", "room", None, {}), ("U_D_RECOFF", "U_J_REC", "lobby", 3.0, {}),
    ("U_REC", "U_J_REC", "room", None, {}),
    ("U_ST_B", "U_J_REC", "lobby", 3.0, {}),
    ("U_J_REC", "U_D_EL", "lobby", 3.0, {}),
    ("U_D_EL", "U_J_EL", "lobby", 3.5, {}),
    ("U_J_EL", "U_X_MAIN", "lobby", 3.5, {}),
    ("U_J_EL", "U_D_FOY", "lobby", 2.0, {}),
    ("U_FOY", "U_D_FOY", "room", None, {}), ("U_FOY", "U_X_N", "room", None, {}),
    ("U_J_EL", "U_D_EC", "lobby", 3.0, {}),
    ("U_D_EC", "U_J_E1", "corridor", 2.2, {}),
    ("U_J_E1", "U_J_E2", "corridor", 2.2, {}),
    ("U_J_E2", "U_J_E3", "corridor", 1.6, {}),   # narrowed by the internal ramp/step in the corridor
    ("U_OFFS", "U_D_OFFS", "room", None, {}), ("U_D_OFFS", "U_J_E2", "landing", 2.2, {}),
    ("U_E1", "U_D_E1", "room", None, {}), ("U_D_E1", "U_J_E3", "landing", 2.2, {}),
    ("U_E2", "U_D_E2", "room", None, {}), ("U_D_E2", "U_J_E3", "landing", 2.2, {}),
    # ---- inter-floor: main open stair, reception <-> first-floor seating area ----
    ("F_ST_T", "U_ST_B", "stair", 1.5, dict(length=STAIR_MAIN_LEN)),
    # ---- first floor ----
    ("F_SM2", "F_D_SM2a", "room", None, {}), ("F_SM2", "F_D_SM2b", "room", None, {}),
    ("F_SM1", "F_D_SM1", "room", None, {}), ("F_SM1", "F_D_SM1S", "room", None, {}),
    ("F_D_SM1S", "F_X_S", "stair", 1.2, dict(length=3.8 / np.sin(np.radians(31)) + 1.5)),
    ("F_D_SM2a", "F_J_W1", "landing", 2.4, {}), ("F_D_SM2b", "F_J_W2", "landing", 2.4, {}),
    ("F_D_SM1", "F_J_W3", "landing", 2.4, {}),
    ("F_J_W1", "F_X_W16", "corridor", 2.4, {}),
    ("F_J_W1", "F_J_W2", "corridor", 2.4, {}),
    ("F_J_W2", "F_J_W3", "corridor", 2.4, {}),
    ("F_J_W2", "F_D_L16", "landing", 2.4, {}),
    ("F_D_L16", "F_J_LOB", "lobby", 4.0, {}),
    ("F_LOB", "F_J_LOB", "room", None, {}),
    ("F_J_LOB", "F_ST_T", "lobby", 4.0, {}),
    ("F_J_LOB", "F_J_T5", "lobby", 3.0, {}),
    ("F_J_LOB", "F_D_L12", "lobby", 4.0, {}),
    ("F_J_T5", "F_J_T4", "corridor", 1.4, {}),
    ("F_J_T4", "F_J_T3", "corridor", 1.3, {}),
    ("F_J_T3", "F_J_T2", "corridor", 1.3, {}),
    ("F_J_T2", "F_J_T1", "corridor", 1.3, {}),
    ("F_TNE", "F_D_TNE", "room", None, {}), ("F_D_TNE", "F_J_T1", "landing", 1.3, {}),
    ("F_TE12", "F_D_TE12", "room", None, {}), ("F_D_TE12", "F_J_T2", "landing", 1.3, {}),
    ("F_TW1", "F_D_TW1", "room", None, {}), ("F_D_TW1", "F_J_T2", "landing", 1.3, {}),
    ("F_TW1", "F_D_TW1a", "room", None, {}), ("F_TW1", "F_D_TW1b", "room", None, {}),
    ("F_D_TW1a", "F_J_TER", "external", 3.0, {}), ("F_D_TW1b", "F_J_TER", "external", 3.0, {}),
    ("F_J_TER", "F_X_TER", "external", 1.8, {}),
    ("F_TW2", "F_D_TW2", "room", None, {}), ("F_D_TW2", "F_J_T3", "landing", 1.3, {}),
    ("F_TE34", "F_D_TE34", "room", None, {}), ("F_D_TE34", "F_J_T3", "landing", 1.3, {}),
    ("F_TW34", "F_D_TW34", "room", None, {}), ("F_D_TW34", "F_J_T4", "landing", 1.3, {}),
    ("F_J_T4", "F_D_SW", "landing", 1.3, {}),
    ("F_D_SW", "F_SW", "landing", 1.1, dict(length=3.0)),
    ("F_SW", "F_X_SW", "landing", 1.1, dict(length=3.5)),
    ("F_D_L12", "F_J_E1", "corridor", 1.6, {}),
    ("F_OFF12", "F_D_OFF12", "room", None, {}), ("F_D_OFF12", "F_J_E1", "landing", 1.6, {}),
    ("F_J_E1", "F_J_E2", "corridor", 1.6, {}),
    ("F_STAFF", "F_D_STAFF", "room", None, {}), ("F_D_STAFF", "F_J_E2", "landing", 1.6, {}),
    ("F_R12C", "F_D_R12C", "room", None, {}), ("F_D_R12C", "F_J_E2", "landing", 1.6, {}),
    ("F_J_E2", "F_J_E3", "corridor", 1.6, {}),
    ("F_J_E3", "F_X_E12N", "corridor", 1.8, {}),
    ("F_J_E3", "F_J_E4", "corridor", 1.6, {}),
    ("F_SM4", "F_D_SM4", "room", None, {}), ("F_D_SM4", "F_J_E4", "landing", 1.6, {}),
    ("F_SM3", "F_D_SM3", "room", None, {}), ("F_D_SM3", "F_J_E4", "landing", 1.6, {}),
]

# %% 6. Flow parameters  [LAB 4] + literature
# Specific flows (persons per second per metre of EFFECTIVE width), SFPE Handbook (Gwynne & Rosenbaum 2016):
#   doors 1.32, corridors 1.30, stairs 7/11 (riser 7 in, tread 11 in) 1.01.
# Effective width = clear width - boundary layers (SFPE): doors 0.15 m each side, corridors 0.20 m,
#   stairs 0.15 m. Lab 4 notes: measured door flows 1.3-1.9 ped/(m s) (Seyfried et al.) - the SFPE
#   value is at the low (conservative) end.
FS = {"door": 1.32, "exit": 1.32, "stair": 1.01, "corridor": 1.30, "lobby": 1.30, "landing": 1.30,
      "external": 1.30, "room": None}
BOUNDARY = {"door": 0.15, "exit": 0.15, "stair": 0.15, "corridor": 0.20, "lobby": 0.20,
            "landing": 0.20, "external": 0.20}


def eff_width(w, kind):
    return max(w - 2 * BOUNDARY[kind], 0.3)


def flow_cap(w, kind):
    """Maximum flow (persons/s) through a door / along a corridor or stair of clear width w."""
    return FS[kind] * eff_width(w, kind)


# %% 7. Occupancy of start nodes
# [NEW]
def area_m2(bbox):
    x0, y0, x1, y1 = bbox
    return m(x1 - x0) * m(y1 - y0)


def occupancy(a):
    """Return (central, upper, rule text) for a room's attribute dict."""
    A = area_m2(a["bbox"])
    use = a["use"]
    if "occ" in a:                                     # explicit guess (lobbies)
        c, u = a["occ"]
        if u is None:
            u = int(np.ceil(A / 1.0))
        return c, u, f"guess {c}; upper ADB 1.0 m2/p"
    if use == "lecture":
        n = a["seats"] + 1
        return n, n, f"{a['seats']} fixed seats + lecturer"
    if use == "teaching_listed":
        return a["seats"] + 1, int(np.ceil(A / 1.0)), f"{a['seats']} seats + lecturer; upper ADB 1.0 m2/p"
    if use == "office_or_meeting":
        return int(np.ceil(A / 6.0)), int(np.ceil(A / 1.0)), "office 6 m2/p; upper meeting room 1.0 m2/p"
    if use == "common_small":
        return int(np.ceil(A / 6.0)), int(np.ceil(A / 1.0)), "staff room: 6 m2/p; upper ADB 1.0 m2/p"
    fc, fu = OCC_RULES[use]
    return int(np.ceil(A / fc)), int(np.ceil(A / fu)), f"{use}: {fc} m2/p central, {fu} m2/p upper"


# %% 8. Build the networkx graph and the tables
# [NEW]
G = nx.Graph()
node_rows = []
for nid, fl, kind, x, y, a in NODES:
    row = dict(id=nid, floor=fl, kind=kind, x_px=x, y_px=y, name=a.get("name", ""))
    if kind == "room":
        x0, y0, x1, y1 = a["bbox"]
        c, u, rule = occupancy(a)
        row.update(bx0=x0, by0=y0, bx1=x1, by1=y1, area_m2=round(area_m2(a["bbox"]), 1),
                   occ_central=c, occ_upper=u, occ_rule=rule)
    if kind in ("door", "exit", "stair"):
        w = a["w"]
        ck = "stair" if kind == "stair" else kind
        row.update(width_m=w, eff_width_m=round(eff_width(w, ck), 2),
                   cap_pps=round(flow_cap(w, ck), 3), width_is_guess=True)
    node_rows.append(row)
    G.add_node(nid, **row)
nodes = pd.DataFrame(node_rows)
for c in ("occ_central", "occ_upper"):
    nodes[c] = nodes[c].astype("Int64")

edge_rows = []
for u, v, kind, w, a in EDGES:
    pu, pv = G.nodes[u], G.nodes[v]
    if "length" in a:
        L = a["length"]
    else:
        L = m(np.hypot(pu["x_px"] - pv["x_px"], pu["y_px"] - pv["y_px"]))
    L = max(L, 0.5)
    row = dict(u=u, v=v, kind=kind, length_m=round(L, 2), floor=pu["floor"] if pu["floor"] == pv["floor"] else "UG-FF")
    if kind != "room":
        row.update(width_m=w, eff_width_m=round(eff_width(w, kind), 2),
                   cap_pps=round(flow_cap(w, kind), 2), area_m2=round(L * w, 1))
    edge_rows.append(row)
    G.add_edge(u, v, **row)
edges = pd.DataFrame(edge_rows)

assert nx.is_connected(G), "network must be connected"
nodes.to_csv(DATA / "nodes.csv", index=False)
edges.to_csv(DATA / "edges.csv", index=False)
for fl, tag in [("UG", "upper_ground"), ("FF", "first")]:
    nodes[nodes.floor == fl].to_csv(DATA / f"nodes_{tag}.csv", index=False)

rooms = nodes[nodes.kind == "room"]
print(f"\nnetwork: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges; "
      f"{(nodes.kind == 'exit').sum()} final exits; {len(rooms)} start nodes")
for fl in ("UG", "FF"):
    r = rooms[rooms.floor == fl]
    print(f"  {fl}: occupancy central {r.occ_central.sum()}, upper {r.occ_upper.sum()} "
          f"(floor area of start nodes {r.area_m2.sum():.0f} m2)")
print(f"  total: central {rooms.occ_central.sum()}, upper {rooms.occ_upper.sum()}")
print(rooms[["id", "name", "area_m2", "occ_central", "occ_upper", "occ_rule"]].to_string(index=False))


# %% 9. Check against Approved Document B: travel distance and exit width
# [NEW] Travel distance = walking distance from the far corner of a room to the nearest FINAL exit (or
# to the head of the main stair, ADB counts a protected stair entrance as the end of horizontal travel;
# the main stair here is OPEN so we measure to the final exit). ADB Vol.2 Table 2.1: office/education
# 18 m one direction, 45 m more than one direction; assembly with seating in rows 15 m / 32 m.
exits = list(nodes.loc[nodes.kind == "exit", "id"])
Gt = G.copy()
for r in rooms.id:                     # rooms are not escape routes for anyone else
    Gt.remove_node(r)
dist_exit = {x: nx.single_source_dijkstra_path_length(Gt, x, weight="length_m") for x in exits}
td_rows = []
for _, r in rooms.iterrows():
    best = np.inf
    for d in G.neighbors(r.id):
        corner = max(np.hypot(cx - G.nodes[d]["x_px"], cy - G.nodes[d]["y_px"])
                     for cx in (r.bx0, r.bx1) for cy in (r.by0, r.by1))
        if G.nodes[d]["kind"] == "exit":
            best = min(best, m(corner))
        for x in exits:
            if d in dist_exit[x]:
                best = min(best, m(corner) + dist_exit[x][d])
    td_rows.append(dict(id=r.id, floor=r.floor, max_travel_to_final_exit_m=round(best, 1)))
td = pd.DataFrame(td_rows)
td.to_csv(DATA / "travel_distances.csv", index=False)
print("\nworst-case travel distance to a final exit (m):")
print(td.sort_values("max_travel_to_final_exit_m", ascending=False).head(6).to_string(index=False))


# %% 10. Figures: the network over each floor plan
# [NEW]
def draw_floor(ax, fl, title):
    x0, y0, x1, y1 = CROP[fl]
    ax.imshow(plan_arr[y0:y1, x0:x1], extent=(x0, x1, y1, y0), alpha=0.55)
    sub = [n for n in G if G.nodes[n]["floor"] == fl]
    pos = {n: (G.nodes[n]["x_px"], G.nodes[n]["y_px"]) for n in G}
    # edges
    for u, v, d in G.edges(data=True):
        if u not in sub or v not in sub:
            continue
        style = dict(room=(":", 1.0, "#52514e"), stair=("-", 3.0, KIND_COL["stair"])).get(
            d["kind"], ("-", 2.0, "#0b0b0b"))
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], ls=style[0], lw=style[1], color=style[2], zorder=2)
        if d["kind"] in ("corridor", "lobby", "external") and d["length_m"] >= 3.0:
            mx, my = (pos[u][0] + pos[v][0]) / 2, (pos[u][1] + pos[v][1]) / 2
            ax.text(mx, my, f"{d['length_m']:.0f}m\nw{d['width_m']:.1f}", fontsize=5.2, ha="center",
                    va="center", color="#0b0b0b", zorder=4,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
    # nodes
    for n in sub:
        a = G.nodes[n]
        k = a["kind"]
        if k == "room":
            s = 12 + 2.2 * a["occ_central"]
            ax.scatter(*pos[n], s=s, color=KIND_COL[k], edgecolor="white", lw=1.0, zorder=5, alpha=0.9)
            ax.text(pos[n][0], pos[n][1] + 1.5, f"{n[2:]}\n{a['occ_central']}/{a['occ_upper']}",
                    fontsize=5.5, ha="center", va="top", zorder=6, color="#0b0b0b",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
        else:
            mk = {"door": "s", "junction": "o", "stair": "^", "exit": "D"}[k]
            sz = {"door": 26, "junction": 14, "stair": 60, "exit": 70}[k]
            ax.scatter(*pos[n], s=sz, marker=mk, color=KIND_COL[k], edgecolor="white", lw=0.8, zorder=6)
            if k in ("exit", "stair"):
                ax.annotate(f"{n[2:]} ({a['width_m']}m)", pos[n], xytext=(4, -6), textcoords="offset points",
                            fontsize=5.8, color=KIND_COL[k], zorder=7, fontweight="bold")
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
    # scale bar 10 m
    sx, sy = x0 + 8, y1 - 8
    ax.plot([sx, sx + 10 * PX_PER_M], [sy, sy], color="k", lw=2.5)
    ax.text(sx + 5 * PX_PER_M, sy - 3, "10 m", ha="center", fontsize=7)
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_xticks([]); ax.set_yticks([])


legend_items = [Line2D([], [], marker=mk, ls="", color=KIND_COL[k], markersize=7, label=KIND_LABEL[k])
                for k, mk in [("room", "o"), ("door", "s"), ("junction", "o"), ("stair", "^"), ("exit", "D")]]
legend_items += [Line2D([], [], color="#0b0b0b", lw=2, label="corridor / lobby edge (label: length, width)"),
                 Line2D([], [], color="#52514e", lw=1, ls=":", label="room edge (seat -> door)"),
                 Line2D([], [], color=KIND_COL["stair"], lw=3, label="stair edge")]

for fl, tag, title in [("UG", "upper_ground", "Upper ground floor (reception level): evacuation network"),
                       ("FF", "first", "First floor: evacuation network")]:
    fig, ax = plt.subplots(figsize=(11, 6.2) if fl == "UG" else (9, 9))
    draw_floor(ax, fl, title)
    ax.legend(handles=legend_items, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    fig.text(0.01, 0.01, "Room labels: node / central / upper occupancy. Node area ~ central occupancy. "
             "Door and stair widths are estimates (scan resolution 0.13 m/px).", fontsize=7, color="#52514e")
    fig.tight_layout()
    fig.savefig(FIG / f"q6a_network_{tag}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# %% 11. Combined schematic: both floors and the stair link
# [NEW] The first floor is drawn above the upper ground floor, aligned on the lift shaft (both plans
# put the lift ~177 px from the left of the building, which is how the stair positions were matched).
LIFT = {"UG": (314, 300), "FF": (809, 707)}
OFF = {"UG": (0, 0), "FF": (LIFT["UG"][0] - LIFT["FF"][0], LIFT["UG"][1] - LIFT["FF"][1] - 150)}
fig, ax = plt.subplots(figsize=(10, 10))
P = {n: (G.nodes[n]["x_px"] + OFF[G.nodes[n]["floor"]][0], G.nodes[n]["y_px"] + OFF[G.nodes[n]["floor"]][1])
     for n in G}
for u, v, d in G.edges(data=True):
    col = KIND_COL["stair"] if d["kind"] == "stair" else ("#a9a8a3" if d["kind"] == "room" else "#0b0b0b")
    lw = 3 if d["floor"] == "UG-FF" else (1 if d["kind"] == "room" else 1.6)
    ax.plot([P[u][0], P[v][0]], [P[u][1], P[v][1]], color=col, lw=lw, ls="--" if d["floor"] == "UG-FF" else "-",
            zorder=1)
for n, a in G.nodes(data=True):
    k = a["kind"]
    s = 10 + 2.2 * a["occ_central"] if k == "room" else {"door": 18, "junction": 10, "stair": 60, "exit": 70}[k]
    mk = {"room": "o", "door": "s", "junction": "o", "stair": "^", "exit": "D"}[k]
    ax.scatter(*P[n], s=s, marker=mk, color=KIND_COL[k], edgecolor="white", lw=0.6, zorder=3)
    if k in ("exit", "room"):
        ax.annotate(n, P[n], xytext=(3, 3), textcoords="offset points", fontsize=6, color="#0b0b0b")
st = [(u, v) for u, v, d in G.edges(data=True) if d["floor"] == "UG-FF"][0]
mx, my = (P[st[0]][0] + P[st[1]][0]) / 2, (P[st[0]][1] + P[st[1]][1]) / 2
ax.annotate(f"main open stair\n{G.edges[st]['length_m']:.1f} m, w {G.edges[st]['width_m']} m\n"
            f"limit {G.edges[st]['cap_pps']:.2f} p/s", (mx, my), xytext=(-150, 0), textcoords="offset points",
            fontsize=8, color=KIND_COL["stair"], arrowprops=dict(arrowstyle="->", color=KIND_COL["stair"]))
ax.text(150, 240, "UPPER GROUND (reception)", fontsize=11, color="#52514e")
yff = min(p[1] for n, p in P.items() if G.nodes[n]["floor"] == "FF")
ax.text(150, yff - 8, "FIRST FLOOR", fontsize=11, color="#52514e")
ax.invert_yaxis(); ax.set_aspect("equal"); ax.axis("off")
ax.legend(handles=legend_items[:5], fontsize=8, loc="upper right", frameon=False)
ax.set_title("Two-floor evacuation network (schematic, first floor drawn above; aligned on the lift shaft)",
             fontsize=10, loc="left")
fig.tight_layout()
fig.savefig(FIG / "q6a_network_combined.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# %% 12. Summary table for the write-up
# [NEW]
summary = (nodes[nodes.kind == "exit"][["id", "floor", "name", "width_m", "cap_pps"]]
           .sort_values(["floor", "id"]))
summary.to_csv(DATA / "exits.csv", index=False)
print("\nfinal exits:\n", summary.to_string(index=False))
print("\nsaved data/nodes.csv, data/edges.csv, figures/q6a_network_*.png")
