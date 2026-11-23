# Coursework Q3 – Assignment modelling on beta-skeleton networks: how the code works

Sources used:
- Coursework sheet `TMM202627CourseworkAssignment.pdf`, Q3.
- Lab sheets: Lab 2 (beta-skeletons), Lab 3 (assignment).
- Lecture slides in `lab3_assignmentModelling/`: `AssignmentLecture01`, `AssignmentLecture02`, `AssignmentLectures-C/D/E`, plus Eddie Wilson's handwritten notes (the scan).
- Your Lab 2 code `lab2_NetworkModelling/qu3.py`, and the lecturer's `BuildBetaSkeletonsExample.mlx`.

Status: parts (a), (b)(i) and (b)(ii) are done. Part (c) is not written yet; section 6 sets out the plan, taken from Lecture C.

---

## 0. Files and how to run them

Run each script from its own folder: `python <script>.py`, or cell-by-cell with the `# %%` markers.

| Part | Script | Makes | Run time |
|---|---|---|---|
| set-up | `q3_setup.py` | `figures/q3_setup.png`; holds the shared functions | 1 s |
| (a) | `3a/q3a_beta_skeletons.py` | `3a/figures/q3a_vary_N.png`, `q3a_vary_beta.png`, `q3a_stats_vs_beta.png`, `q3a_chosen_network.png`; `3a/data/nodes.csv`, `arcs.csv` | 20 s |
| (b)(i) | `3b/q3bi_k_shortest_routes.py` | `3b/figures/q3bi_routes_small_k.png`, `q3bi_street_usage_large_k.png`, `q3bi_lengths_overlap_time.png`; `3b/data/routes_k20.json` | 10 s |
| (b)(ii) | `3b/q3bii_ue_so_routes.py` | `3b/figures/q3bii_route_flows_k{2,3,4,5}.png`, `q3bii_flow_maps_k{2,3,4,5}.png`, `q3bii_cost_poa_routes.png`, `q3bii_so_unfairness.png`; `3b/data/route_results.csv` | 15 s |
| (c)(i) | `3c/q3ci_link_variables.py` (needs `pip install quadprog`) | `3c/figures/q3ci_flow_maps.png`, `q3ci_cost_poa_streets.png`; `3c/data/link_results.csv`, `link_flows.npz` | 2.5 min |

The order matters, because each part uses the data the one before it saved:

```
q3_setup.py  ->  3a (saves the network)  ->  3b(i) (saves the routes)  ->  3b(ii) (saves the results)  ->  (c)
```

**Where the code comes from.** Every block in every script carries one of these tags:

- `[LAB 2]` copied unchanged from your `lab2_NetworkModelling/qu3.py`;
- `[LAB 2 mod]` copied from it, with the changes listed;
- `[LAB 3]` maths taken from the Lab 3 sheet and lectures;
- `[TOOLBOX]` a library routine (networkx, scipy);
- `[NEW]` written for the coursework with AI help.

`[MLX]` notes point to the matching line of the lecturer's livescript.

---

## 1. The lecture theory Q3 relies on (solved examples)

### 1.1 What "assignment" means (Lecture 01)

> "Supposing demand is fixed. How will people travel? … by what route? The split over these choices is called the **assignment**."

- All the factors (time, money, convenience) are rolled into one **cost**.
- Travellers are **rational actors**: each tries to minimise their own cost.

**Link cost function.** The cost per user on link $i$, when its flow is $x_i$, is **affine**:

$$c_i(x_i) = a_i + b_i x_i$$

- $a_i$ is the **free-flow cost**: the cost on an empty road.
- $b_i$ is the **congestibility**: roughly 1/capacity.

The handwritten notes write this as $f_i(x_i) = a_i + b_i x_i$ and label the two parts "free-flow travel cost" and "congestibility". Lecture 01 also mentions more realistic options: BPR (power 4), and a finite-capacity queueing cost $a + bx/(1 - x/x_{max})$.

> **Q3 uses:** $a_i$ = length of street $i$, and $b_i = 1$ on every street.

### 1.2 User Equilibrium, System Optimum and Price of Anarchy

- **Wardrop's principle (User Equilibrium, UE):** "the costs of the used routes will be equal and less than or equal to the costs of the unused routes." Nobody can save by switching on their own.
- **System Optimum (SO):** minimise the **total system cost**

  $$f = \sum_i x_i\, c_i(x_i)$$

  This is the cost per user times the number of users, added up over the links.
- **Price of Anarchy:**

  $$\text{PoA} = \frac{f_{UE}}{f_{SO}} \ge 1$$

  For affine costs the theoretical maximum is $4/3$.
- **Average cost per user:** the system cost divided by $d$. The lecture often uses this.

### 1.3 Worked example 1: Pigou's network (Lecture 01, solved)

Two parallel links from O to D, with demand $d$:

$$c_1(x_1) = x_1, \qquad c_2(x_2) = 1, \qquad x_1 + x_2 = d, \qquad x_1, x_2 \ge 0$$

Link 1 is short but congests; link 2 is long but has unlimited capacity.

**UE, by Wardrop:**

- **If $d \le 1$:** put everyone on link 1. Then $c_1 = d \le 1 = c_2$, so the unused link is no cheaper, and this is a UE. So $x_1 = d$, $x_2 = 0$, and $f_{UE} = d \cdot d = d^2$.
- **If $d > 1$:** both links are used and their costs must be equal: $x_1 = 1$, so $x_2 = d - 1$. Both cost 1 per user, so $f_{UE} = 1\cdot 1 + (d-1)\cdot 1 = d$.

**SO:** minimise $f = x_1^2 + x_2$. Substituting $x_2 = d - x_1$ gives $f(x_1) = x_1^2 - x_1 + d$.

- Setting $f'(x_1) = 2x_1 - 1 = 0$ gives $x_1 = 1/2$. This is allowed when $d \ge 1/2$, and then $f_{SO} = \tfrac14 - \tfrac12 + d = d - \tfrac14$.
- If $d < 1/2$, the minimum is at the boundary $x_1 = d$, so $f_{SO} = d^2$.

**PoA at $d = 1$:**

$$\text{PoA} = \frac{f_{UE}}{f_{SO}} = \frac{1}{1 - 1/4} = \frac{4}{3}$$

This is the maximum possible for affine costs.

**The lecture also notes that SO is "unfair":** for $d > 1/2$, SO users on link 1 pay $1/2$ while those on link 2 pay $1$.

### 1.4 Two ways to solve UE

**(i) The complementarity method (Lecture 01).** Guess which links are used, set their costs equal, solve, then check that the unused links are no cheaper. In general, for each subset $I = \{i_1, \dots, i_m\}$:

$$c_{i_1}(x_{i_1}) = \dots = c_{i_m}(x_{i_m}) =: C, \quad \text{then check } c_i(0) \ge C \text{ for } i \notin I$$

The lecture says that handling the cases this way "is a bit of a nightmare!!!" With $n$ choices there are $2^n - 1$ subsets to try.

**(ii) Beckmann's trick.** UE is the minimiser of the **Beckmann function**

$$\hat f = \sum_i \int_0^{x_i} c_i(\tilde x)\, d\tilde x$$

subject to the same constraints. For affine costs:

$$\hat f = \sum_i \left(a_i x_i + \tfrac12 b_i x_i^2\right) \qquad \text{compared with} \qquad f = \sum_i \left(a_i x_i + b_i x_i^2\right)$$

So UE and SO are both quadratic minimisation problems. The only difference is a factor of ½ on the quadratic term.

For Pigou: $\hat f = \tfrac12 x_1^2 + x_2$, while $f = x_1^2 + x_2$.

### 1.5 Worked example 2: the Braess network (Lecture 02, solved at $d = 1$)

**The network:**

- **Links:** 1 O→N with $c_1 = x_1$; 2 N→D with $c_2 = 1$; 3 O→S with $c_3 = 1$; 4 S→D with $c_4 = x_4$; 5 N→S with $c_5 = 0$ (a perfect short cut).
- **Routes:** North = {1, 2}, South = {3, 4}, Midtown = {1, 5, 4}, with route flows $y_N, y_S, y_M$.

The link flows come from the route flows: $x_1 = y_N + y_M$ and $x_4 = y_S + y_M$. So the route costs are:

$$c_N = 1 + y_N + y_M, \qquad c_S = 1 + y_S + y_M, \qquad c_M = y_N + y_S + 2y_M$$

**UE at $d = 1$: everyone takes Midtown** ($y_M = 1$). Check: $c_M = 2$, $c_N = 1 + 0 + 1 = 2$, $c_S = 2$. No unused route is cheaper, so this is a UE, with $f_{UE} = 1 \times 2 = 2$.

**SO:** $y_N = y_S = \tfrac12$, $y_M = 0$. Then $c_N = c_S = \tfrac32$, so $f_{SO} = \tfrac32$.

**The paradox.** That SO is also the UE of the network *with link 5 deleted*. So closing the short cut lowers everyone's cost from 2 to 3/2. Adding capacity can make selfish routing worse.

### 1.6 Links and routes: the key slides for Q3 (Lecture C and the handwritten notes)

**The link–route incidence matrix $A$:** $A_{ij} = 1$ if route $j$ uses link $i$, and 0 otherwise. Then

$$x = A\,y$$

where $x$ holds the link flows and $y$ the route flows. For Braess, with links 1–5 as rows and routes N, S, M as columns:

$$A = \begin{pmatrix}1&0&1\\1&0&0\\0&1&0\\0&1&1\\0&0&1\end{pmatrix}$$

Lecture C, "More routes than links?":

> "You cannot (uniquely) determine route flows $y$ from link flows $x$. Traffic assignment problems (UE and SO) have a **unique solution in link flows but not usually in route flows**. For real-world networks the number of all possible routes is very large indeed."
>
> "Possible coping strategy (!!!!): **compute only with some of the possible routes (n shortest / most plausible ones?)**. Compute the link-route incidence matrix A … require $y_1 + \dots + y_n = d$ and $y_i \ge 0$."

**This is exactly Q3(b).**

**The route-variable formulation (Lecture C, "Doing it in route variables"):**

$$\min_y\; g_\theta(Ay) = (A^\top a)^\top y + \theta\, y^\top A^\top \mathrm{diag}(b)\, A\, y \quad \text{subject to} \quad y \ge 0,\; \mathbf 1^\top y = d$$

with **$\theta = 1$ giving SO** and **$\theta = \tfrac12$ giving UE (Beckmann)**. The handwritten notes write $H = \mathrm{diag}(b)$ and give the route costs at the solution $y^*$ as $A^\top(a + b \circ x^*)$, with $x^* = Ay^*$.

The lecture comments: "Doing it in route variables – **not usually recommended**."

**The link-variable formulation (Lecture C, "summing up"):**

$$\min_x\; a^\top x + \theta\, x^\top \mathrm{diag}(b)\, x \quad \text{subject to} \quad x \ge 0,\; Bx = s$$

- $B$ is the **node–link incidence matrix**, named in the handwritten notes.
- $s$ holds the sources and sinks.
- "Routes and route variables need not even be computed at all." The lecture solves this with MATLAB's `quadprog`.

**This is Q3(c).**

**Lecture D** (multiple OD pairs) generalises $\mathbf 1^\top y = d$ to $My = d$, where $M$ is the OD–route incidence matrix. It warns that the link formulation then needs flows "coloured" by OD pair. **Q3 has one OD pair, so none of this is needed.**

**Lecture E** (stochastic UE, logit) is not part of Q3.

---

## 2. The set-up and part (a): beta-skeleton networks

### 2.1 The junctions (`random_nodes` [LAB 2], `make_nodes` [NEW])

- $N$ points are placed uniformly at random in the unit square $(0,1)\times(0,1)$.
- Then the two corners are added: node $N$ is the origin $O = (0,0)$, and node $N+1$ is the destination $D = (1,1)$.
- That's $N + 2$ nodes in total.
- The lecturer's equivalent is `nodeCoordinates = L*rand(numNode,2)`.

### 2.2 Which pairs get a street (the lune beta-skeleton)

For two junctions $p, q$ with distance $d_{pq} = |q - p|$, the **forbidden region** is the *lune*: the intersection of two open discs, each of radius

$$R = \frac{\beta\, d_{pq}}{2}$$

with centres on the line through $p$ and $q$:

$$c_1 = \left(1 - \tfrac{\beta}{2}\right)p + \tfrac{\beta}{2}\,q, \qquad c_2 = \tfrac{\beta}{2}\,p + \left(1 - \tfrac{\beta}{2}\right)q$$

**Rule: build street $pq$ unless some other junction lies strictly inside the lune.** In code, `blocked()` tests $|r - c_1| < R$ and $|r - c_2| < R$ for every other point $r$.

**The special cases** (see Aldous & Shun 2010, and the Lab 2 sheet):

- **$\beta = 1$:** $c_1 = c_2 = (p+q)/2$ and $R = d_{pq}/2$. The lune is the circle with diameter $pq$. This is the **Gabriel graph**: blocked if some $r$ sees $pq$ at an angle greater than 90°, i.e. $(p - r)\cdot(q - r) < 0$.
- **$\beta = 2$:** $c_1 = q$, $c_2 = p$ and $R = d_{pq}$. The lune is the overlap of discs of radius $d_{pq}$ centred on $p$ and on $q$. This is the **Relative Neighbourhood Graph (RNG)**: blocked if some $r$ has $\max(|rp|, |rq|) < |pq|$.
- **In between:** the lune grows as $\beta$ grows, so streets only ever disappear. The family is nested:

  $$\text{RNG} \subseteq \text{skeleton}(\beta) \subseteq \text{Gabriel} \qquad (1 \le \beta \le 2)$$

**Speed-up (`delaunay_edges`).** For $\beta \ge 1$, every skeleton street is also an edge of the Delaunay triangulation, so only those (at most $3N - 6$) pairs are tested, not all $\binom{N}{2}$ pairs.

**Connectivity.** The RNG contains the minimum spanning tree, so every skeleton with $1 \le \beta \le 2$ is connected. `build_network` asserts this.

**Why lune and not circle-based.** Only the lune family contains *both* the Gabriel graph ($\beta = 1$) and the RNG ($\beta = 2$), as Q3 requires. The lecturer's toolbox `CircleBetaSkeletonGraph` is circle-based and uses a different $\beta$ scale, from −1 to 1. We tested circle-based skeletons: for $\beta > 1$ they fragment almost immediately. At $\beta = 1.25$ there were 145 streets in 57 pieces, with no O→D route.

### 2.3 Road lengths, and two-way streets

Each street's length is its straight-line (Pythagoras) length:

$$a_{pq} = \sqrt{(x_q - x_p)^2 + (y_q - y_p)^2}$$

In code this is `weight = np.linalg.norm(pts[i] - pts[j])`.

**Example:** junction 0 is at $(0.5118, 0.9505)$ and junction 11 at $(0.4852, 0.9807)$. The length is $\sqrt{0.0266^2 + 0.0303^2} = 0.0403$.

**Two-way streets (`two_way`).** Each street $u$–$v$ becomes two arcs, $u \to v$ and $v \to u$, with the same length. This matters because flows must be $\ge 0$: with only one arc per street, traffic could only use the street in one direction. Lab 3 found exactly this bug in the provided `.mlx`.

### 2.4 Checks in `q3a_beta_skeletons.py`

1. $\beta = 1$ matches a brute-force, all-pairs Gabriel graph exactly, and $\beta = 2$ matches the brute-force RNG. Both brute-force versions use the textbook definitions, with no Delaunay shortcut.
2. Streets only disappear as $\beta$ rises from 1 to 2.
3. There are exactly twice as many arcs as streets, and each pair of arcs has the same length.

### 2.5 Results (exemplar plots)

**Varying N at $\beta = 1.5$:**

| N | 20 | 50 | 100 | 200 | 500 | 1000 |
|---|---|---|---|---|---|---|
| streets | 26 | 68 | 143 | 291 | 738 | 1481 |
| mean degree | 2.36 | 2.62 | 2.80 | 2.88 | 2.94 | 2.96 |

**Varying $\beta$ on the same 200 junctions:**

| β | 1.0 (Gabriel) | 1.2 | 1.4 | 1.6 | 1.8 | 2.0 (RNG) |
|---|---|---|---|---|---|---|
| streets | 387 | 335 | 304 | 279 | 262 | 247 |
| total length | 27.1 | 22.3 | 19.0 | 16.8 | 15.4 | 14.2 |

**The trade-off (averaged over 20 random networks, N = 200):** raising $\beta$ from 1 to 2 cuts the total road length from 25.8 to 13.7. But the shortest O→D route rises from 1.11× to 1.25× the straight line $\sqrt 2$.

### 2.6 The single network used for (b) and (c)

**N = 200, lune β = 1.5, seed 1:** 202 nodes, 291 streets, 582 arcs, total length 17.9. O has 2 streets and D has 3. The shortest O→D route is 1.5818.

**Why β = 1.5:**

- It's in the middle of the Gabriel–RNG range.
- The literature places real road networks within $1 \le \beta \le 2$. Adamatzky (2014) says this for highways in many countries. Watanabe (2005, 2008) found the RNG matches Japanese road networks. Aldous & Shun (2010) conjecture that efficient networks sit near the Gabriel end.
- It was the best fit to Bristol's streets in Lab 2 Q11.

**Why N = 200:**

- The lecturer's livescript uses `numNode = 200`.
- The theory papers use N ≈ 500–2,500, but only to average statistics.
- At N = 200, UE spreads over hundreds of routes, which keeps (c)(ii) interesting, while repeated QP solves and the plots stay manageable.

**Why seed 1:** it's the first seed where both O and D have at least 2 streets, so there's no forced single-street bottleneck at the origin.

---

## 3. Part (b)(i): the k shortest simple routes

### 3.1 What is computed

A **route** is a list of nodes $[O, n_1, n_2, \dots, D]$, each step along an arc. Its length is

$$L(\text{route}) = \sum_{\text{arcs } e \text{ on route}} a_e$$

A route is **simple** if no node appears twice. We want the $k$ simple routes with the smallest $L$, in order.

### 3.2 The tool: Yen's algorithm (`networkx.shortest_simple_paths`) [TOOLBOX]

Reference: J. Y. Yen, "Finding the K Shortest Loopless Paths in a Network", *Management Science* 17(11), 1971.

```python
list(islice(nx.shortest_simple_paths(G, O, D, weight="weight"), k))
```

The function is a generator that yields routes shortest first. `islice` stops it after $k$ routes.

**How Yen's algorithm works:**

1. **Route 1** is the ordinary shortest path, found with Dijkstra's algorithm.
2. **To find route $j+1$:** take each node of route $j$ as a "spur node", keeping the route unchanged up to it (the "root"). Then:
   - block the next arc used by any earlier route that has the same root, so the new route must branch off differently;
   - **block every node in the root, so the new route cannot come back to them. This is what makes every route simple;**
   - run Dijkstra from the spur node to D. The result is root + spur path, a candidate route.
3. Route $j+1$ is the shortest candidate that hasn't already been chosen.

The cost is about $O(kN^3)$ in the worst case. In practice here it's about 7 ms per route: 1.4 s for $k = 200$.

### 3.3 Checks

1. Every route starts at O, ends at D, steps only along real arcs, and has no repeated node: `len(set(route)) == len(route)`.
2. The routes are all different, and their lengths never decrease.
3. Route 1's length equals the separate Dijkstra result.
4. **Brute force.** On a 17-node network, every simple O→D route was listed (118 of them) and sorted. Yen's first 30 match the true 30 shortest exactly.

### 3.4 Results

| k | length of k-th route | above shortest | streets used by first k |
|---|---|---|---|
| 1 | 1.5818 | 0% | 22 |
| 2 | 1.6079 | 1.65% | 39 |
| 5 | 1.6321 | 3.18% | 48 |
| 10 | 1.6409 | 3.73% | 56 |
| 50 | 1.6708 | 5.62% | 113 |
| 200 | 1.6979 | 7.34% | 147 |

What the routes look like:

- **Route 2** is a genuinely different southern corridor. It shares only 34% of its length with route 1.
- **Routes 3–5** are near-copies of route 1 with small detours.
- The streets at O and D are on almost every route.

---

## 4. Part (b)(ii): UE and SO in route variables (solved)

### 4.1 Setting up the matrices

- $m = 582$ arcs, with free-flow costs $a_e$ (lengths) and $b_e = 1$.
- $k$ routes, with route flows $y = (y_1, \dots, y_k)$ and total demand $d$.
- `incidence_matrix(routes)` builds the $m \times k$ matrix $A$ ($A_{er} = 1$ if route $r$ uses arc $e$), so that $x = Ay$.

Now define:

$$\alpha = A^\top a \quad (\alpha_r = \text{free-flow length of route } r), \qquad P = A^\top \mathrm{diag}(b) A$$

With $b = 1$, $P = A^\top A$, so

$$P_{rs} = \text{number of arcs that routes } r \text{ and } s \text{ have in common}$$

$P_{rr}$ is the number of arcs in route $r$. **So with $b = 1$, how much one route's traffic slows another depends only on how many arcs they share, not on how long those arcs are.**

For our network and $k = 5$:

$$P = \begin{pmatrix}22&5&21&19&14\\5&22&4&6&7\\21&4&23&18&13\\19&6&18&23&15\\14&7&13&15&20\end{pmatrix}, \qquad \alpha = (1.5818,\ 1.6079,\ 1.6115,\ 1.6237,\ 1.6321)$$

$A$ has full column rank 5, so $P$ is positive definite, the objective is strictly convex in $y$, and the route flows are **unique**. At $k = 10$ the rank is only 9, so route flows would no longer be unique, although link flows always are.

### 4.2 Route costs, Beckmann and system cost written in $y$

The route cost is the sum of the link costs along the route:

$$C = A^\top c = A^\top(a + b \circ x) = A^\top a + A^\top \mathrm{diag}(b) A y = \alpha + P y$$

(This is the handwritten notes' $A^\top(a + b\circ x^*)$.)

$$\text{Beckmann (UE):}\quad \hat f(y) = \sum_e \left(a_e x_e + \tfrac12 b_e x_e^2\right) = \alpha^\top y + \tfrac12\, y^\top P y$$

$$\text{System cost (SO):}\quad f(y) = \sum_e x_e(a_e + b_e x_e) = \alpha^\top y + y^\top P y$$

These are Lecture C's $g_{1/2}$ and $g_1$. Both are minimised subject to $y \ge 0$ and $\sum_r y_r = d$.

The gradients are:

$$\frac{\partial \hat f}{\partial y_r} = \alpha_r + (Py)_r = C_r \quad \text{(the route cost)}$$

$$\frac{\partial f}{\partial y_r} = \alpha_r + 2(Py)_r = \text{marginal route cost}$$

The marginal cost of each link is $\frac{d}{dx}[x(a + bx)] = a + 2bx$: the delay to yourself, plus the extra delay you cause everyone else.

### 4.3 Why minimising these gives Wardrop (the KKT conditions)

Write the Lagrangian with multiplier $\lambda$ for $\sum y_r = d$ and $\mu_r \ge 0$ for $y_r \ge 0$. At the minimum:

$$\frac{\partial F}{\partial y_r} = \lambda + \mu_r, \qquad \mu_r \ge 0, \qquad \mu_r\, y_r = 0$$

So, for $F = \hat f$:

- **if route $r$ is used ($y_r > 0$):** $\mu_r = 0$, so $C_r = \lambda$. All used routes have the same cost $\lambda$.
- **if route $r$ is unused ($y_r = 0$):** $C_r = \lambda + \mu_r \ge \lambda$. It is no cheaper.

**That is exactly Wardrop's principle.** For $F = f$ you get the same statement with marginal route costs.

Because the problem is convex with linear constraints, these conditions are **sufficient** as well as necessary. That's why the code's Wardrop check proves the answer is optimal.

### 4.4 Worked example 3: k = 2 on our network, solved by hand

For the first two routes:

- $\alpha_1 = 1.58183$, $\alpha_2 = 1.60792$, so $\Delta\alpha = \alpha_2 - \alpha_1 = 0.026087$;
- $P_{11} = P_{22} = 22$ (each route has 22 arcs), and $P_{12} = 5$ (they share 5 arcs: the ones at the ends).

The route costs are:

$$C_1 = \alpha_1 + 22y_1 + 5y_2, \qquad C_2 = \alpha_2 + 5y_1 + 22y_2$$

**UE, by complementarity.**

- *Only route 1 used* ($y_1 = d$, $y_2 = 0$): we need $C_1 \le C_2$, i.e. $\alpha_1 + 22d \le \alpha_2 + 5d$, so

  $$d \le \frac{\Delta\alpha}{22 - 5} = \frac{0.026087}{17} = 0.001535$$

- *Both routes used* ($d > 0.001535$): set $C_1 = C_2$ with $y_2 = d - y_1$:

  $$\alpha_1 + 22y_1 + 5(d - y_1) = \alpha_2 + 5y_1 + 22(d - y_1) \;\Rightarrow\; 34y_1 = \Delta\alpha + 17d$$

  $$\boxed{y_1^{UE} = \frac{d}{2} + \frac{\Delta\alpha}{34} = \frac d2 + 0.000767}$$

**SO, using marginal costs** $\alpha_r + 2(Py)_r$:

- *Only route 1 used* while $\alpha_1 + 44d \le \alpha_2 + 10d$, i.e. $d \le \Delta\alpha/34 = 0.000767$. **That's half the UE threshold:** the planner opens route 2 earlier.
- *Both routes used:* $68y_1 = \Delta\alpha + 34d$, so

  $$\boxed{y_1^{SO} = \frac d2 + \frac{\Delta\alpha}{68} = \frac d2 + 0.000384}$$

**Numbers at $d = 0.01$:**

| | $y_1$ | shares | route costs $C_1, C_2$ | system cost | avg cost |
|---|---|---|---|---|---|
| UE | 0.005767 | 0.577 / 0.423 | 1.72988 = 1.72988 (equal ✓) | 0.0172988 | 1.72988 |
| SO | 0.005384 | 0.538 / 0.462 | 1.72336, 1.73640 (unequal) | 0.0172938 | 1.72938 |

- **PoA** $= 0.0172988 / 0.0172938 = 1.00029$.
- **Under SO the two routes' actual costs differ**, while the *marginal* costs are equal (both 1.86488). This is Lecture 01's "SO is unfair" point.
- **As $d \to \infty$**, both shares tend to $\tfrac12$, because $P_{11} = P_{22}$. UE and SO become identical and PoA → 1.

These hand results agree with `q3bii_ue_so_routes.py` to every printed digit: the script also gives $\text{TC}_{UE}(k=2, d=0.01) = 0.017299$ and PoA $= 1.000289$.

### 4.5 How the code solves the general case

- **`solve(A, d, kind)`** calls `scipy.optimize.minimize(method="SLSQP")` [TOOLBOX]:
  - bounds $0 \le p_r \le 1$, and the equality constraint $\sum p_r = 1$;
  - it works with the shares $p = y/d$ and divides the objective by $d$. That doesn't move the minimum, but it keeps the numbers a sensible size for every $d$ from $10^{-4}$ to 10;
  - it's given the exact gradient: route costs for UE, marginal route costs for SO;
  - `objective`, `gradient`, `shares_minus_1` and `shares_minus_1_gradient` are separate top-level functions. The extra inputs reach them through `args=(A, d, kind)`.
- **`solve_by_complementarity(A, d, kind)`** is the Lecture 01 method automated, used as an independent check. For each of the $2^k - 1$ guesses $S$ of used routes, it solves the linear system

  $$\theta' P_{SS}\, y_S - \lambda \mathbf 1 = -\alpha_S, \qquad \mathbf 1^\top y_S = d$$

  with $\theta' = 1$ for UE and $\theta' = 2$ for SO. It keeps the guess with $y_S \ge 0$ and every unused route costing at least $\lambda$.
- **Scan:** $k = 1, \dots, 5$, and 61 log-spaced demands from $10^{-4}$ to 10, giving 610 UE/SO pairs.

**Why that range of $d$:** typical arcs are about 0.06 long and routes have about 22 arcs. Congestion ($b\,x \approx x$) starts to matter when $x$ is about $10^{-3}$–$10^{-2}$, and dominates by $d \approx 1$.

### 4.6 Checks (all pass)

1. **Wardrop:** used routes have equal cost (to $10^{-7}$ relative) and unused routes are no cheaper. For SO, the same holds with marginal costs.
2. scipy agrees with the complementarity method for every $k$ and $d$.
3. Exactly $d$ vehicles are assigned every time.
4. $\text{PoA} \ge 1$ everywhere.
5. With $k = 1$, UE = SO.
6. SO cost never rises when $k$ grows, because more routes can't hurt the planner.

Also reported: adding a route never made the UE cost go up (0 of 244 cases), so there's **no Braess effect** in this route set.

### 4.7 Results (k = 5)

| d | routes used (UE / SO) | avg cost UE | avg cost SO | PoA |
|---|---|---|---|---|
| 0.001 | 1 / 2 | 1.6038 | 1.6034 | 1.0003 |
| 0.01 | 2 / 3 | 1.7299 | 1.7287 | 1.0007 |
| 0.1 | 4 / 5 | 2.8516 | 2.8503 | 1.0005 |
| 1 | 4 / 4 | 13.965 | 13.965 | 1.0000 |
| 10 | 4 / 4 | 125.11 | 125.11 | 1.0000 |

**Routes switch on as demand rises:**

- **UE:** route 2 switches on at $d \approx 0.0015$, then route 5 at about 0.014, route 3 at about 0.03 and route 4 at about 0.12.
- **SO:** each route switches on at roughly half the UE demand.

**At high demand the shortest route (route 1) is abandoned completely.** It shares 14–21 arcs with routes 3–5, so it takes congestion from all of them. At $d = 10$ its cost is 1.05 above the routes in use.

**Average cost against $k$, at $d = 1$:**

| k | 1 | 2 | 5 |
|---|---|---|---|
| avg cost | 23.6 | 15.1 | 14.0 |

Most of the gain comes from route 2, the only genuinely separate corridor.

**PoA is at most 1.0019.** That's far below 4/3, because:

- all routes have nearly equal free-flow lengths (within 3%);
- $b$ is the same on every arc;
- at high $d$ the $\alpha$ terms stop mattering, so UE and SO coincide.

The peaks occur where new routes switch on.

**The last street into D carries 100% of the traffic for every $k$ and $d$.** It's a built-in bottleneck.

**Other values of $k$.** `q3bii_route_flows_k{2,3,4}.png` and `q3bii_flow_maps_k{2,3,4}.png` show the same plots for smaller $k$:

- **k = 2:** both shares tend to ½ at high $d$, as section 4.4 predicts, because $P_{11} = P_{22}$.
- **k = 3:** at $d = 1$ the split is 0.18 / 0.50 / 0.32 (UE) and 0.17 / 0.50 / 0.33 (SO). Route 2 always takes about half, because it's the only route that avoids route 1's arcs.

### 4.8 SO "unfairness" (`q3bii_so_unfairness.png`)

Lecture 01 says SO "achieves lower system costs … [but] it is unfair". The reason:

- **SO equalises the *marginal* route costs** $\alpha_r + 2(Py)_r$.
- **The *actual* route costs** $\alpha_r + (Py)_r$ that drivers pay are generally **not** equal.
- **At UE, every used route has the same actual cost.**

The figure measures this for $k = 2, \dots, 5$:

- **Left panel ($k = 5$):** each SO route's actual cost compared with the common UE cost.
  - SO drivers on **route 1 (the shortest) pay less than at UE**, by up to 0.85%.
  - Drivers the planner sends on the **detour routes 2, 4 and 5 pay more**, by up to about 1%.
  - So the planner lowers the total by making some drivers take a worse deal.
- **Middle panel:** the gap between the dearest and cheapest used SO route.
  - **Up to 1.48% for $k = 5$**, at $d \approx 0.008$, and 0.82% for $k = 2$.
  - It is zero below the SO threshold (one route), and tends to 0 at high $d$, where UE and SO coincide.
- **Right panel:** the share of drivers who pay more under SO than under UE.
  - 50% for $k = 2$ at high $d$, and up to 83% for $k = 3$.
  - Caution: this counts even tiny losses. At high $d$ the left panel shows the losses shrinking towards zero.

**Takeaway:** on this network SO is fairer than in Pigou's example. There the SO users on the two links paid ½ and 1, a factor of 2. Here the spread is at most about 1.5%, because the routes have similar lengths and the same $b$. That fits PoA ≤ 1.0019: there is very little to gain by coordinating, so little unfairness is needed to get it.

---

## 5. Things to say critically (from the lectures and the results)

- **Restricted route sets.** Using only $k$ routes gives an *approximate* assignment. Lecture C: "Doing it in route variables – not usually recommended." The k-shortest routes overlap heavily (routes 3–5 are close to route 1), so small $k$ adds little real choice.
- **Uniqueness.** Link flows are unique and route flows are not (Lecture C). For $k \le 5$ they happen to be unique here; at $k = 10$ they're not. So compare methods on link flows and system cost.
- **The cost model.** $b = 1$ per arc means a 0.005-long arc congests exactly as much as a 0.2-long arc, and there's no capacity limit. BPR or finite-capacity costs (Lecture 01 "Extensions") would be more realistic. The single-point origin and destination also force all traffic onto a few streets; Lab 3 Q12 suggests spreading them with zone connectors.
- **SO fairness** (Lecture 01). SO equalises *marginal* costs, not actual costs, so some SO users pay more than others. See the $d = 0.01$ example (1.723 vs 1.736) and section 4.8: the spread is at most 1.48%, and the drivers sent on detours lose while route-1 drivers gain.

---

## 6. Part (c)

### 6.1 (c)(i), done: the lecturer's MATLAB converted to Python (`3c/q3ci_link_variables.py`)

The script follows the sections of `BigNetworkExperiments.mlx` in order. Each line is marked `''' TAKEN FROM LAB CODE '''` (a direct translation, with the original MATLAB in a comment alongside), `''' ADAPTED FROM LAB CODE '''` (changed to fit Q3, with the reason), or `''' NEW '''`.

**Taken directly from the lab code:**

- `a` = arc lengths, `b` = ones;
- `s` (+1 at O, −1 at D);
- the loop that builds `B` (+1 where an arc leaves a node, −1 where it enters);
- `Aeq = B`, `beq = d*s`, `LB = 0`, `H = diag(b)` (UE), `f = a`;
- the example run at `d = 0.001`.

**Adapted to fit Q3:**

- **The network:** loaded from part (a), not built with the ProximityGraphs toolbox.
- **Two-way streets:** MATLAB's undirected `graph` lists each street once, so with x ≥ 0 it's one-way only. We use 2 arcs per street.
- **O and D:** the corner nodes 200 and 201, because Python counts from 0.
- **System cost:** the livescript's `a'*x + x'*H*x` is only right when H = diag(b), i.e. the UE run. We always use `a@x + x@(b*x)`.

**New:**

- **SO:** H = 2 diag(b). The livescript only mentions this in a comment.
- **`quadprog_matlab()` wrapper:** maps MATLAB's `quadprog(H,f,[],[],Aeq,beq,LB,[])` onto Python's `quadprog.solve_qp(G, a, C, b, meq)`, which minimises ½xᵀGx − aᵀx subject to Cᵀx ≥ b. So G = H, a = −f, and C = [Aeq; I]ᵀ.
- **One row of B dropped (D's):** the rows of B add up to zero, so one is redundant. MATLAB copes with that; the Python Goldfarb–Idnani solver needs independent equality rows.
- **Checks:**
  1. Bx = ds and x ≥ 0;
  2. no street is used in both directions;
  3. **Wardrop in link variables** (the Lab 3 Q10(d) idea). Weight each arc by $a + bx$ (UE) or $a + 2bx$ (SO), find the cheapest cost $\pi_v$ from O to every node, and check that every used arc has zero slack, $\pi_u + c_{uv} - \pi_v = 0$;
  4. the link flows match an independent path-based solver (gradient projection, from the Lab 3 answers);
  5. PoA ≥ 1.
- **A demand scan** over the same 61 values of $d$ as (b)(ii), saved for (c)(ii), plus the plots.

**Results (link variables, all routes allowed):**

| d | streets used UE / SO | avg cost UE | avg cost SO | PoA |
|---|---|---|---|---|
| 0.001 | 22 / 39 | 1.6038 | 1.6034 | 1.0003 |
| 0.01 | 76 / 88 | 1.7165 | 1.7083 | 1.0048 |
| 0.1 | 175 / 195 | 2.2799 | 2.2590 | 1.0093 |
| 1 | 235 / 258 | 6.6278 | 6.6132 | 1.0022 |
| 10 | 274 / 278 | 49.157 | 49.154 | 1.0001 |

**Already visible for (c)(ii):**

- **Cost:** at $d = 1$ the link-variable UE costs **6.63** per vehicle, against **13.96** for the best route-restricted case ($k = 5$).
- **Streets:** it uses 235 streets, against 48 for $k = 5$.
- **PoA:** it peaks at about **1.0096** near $d \approx 0.1$, five times the route-restricted maximum.
- **Low demand:** at $d = 0.001$, both formulations give exactly the same answer.

### 6.2 (c)(ii), still to do

The formulation solved in (c)(i), for reference:

$$\min_x\; a^\top x + \theta\, x^\top x \quad (\theta = \tfrac12 \text{ UE}, \; 1 \text{ SO}) \quad \text{subject to} \quad x \ge 0,\; Bx = s$$

- $B$ is the $202 \times 582$ node–arc incidence matrix: $B_{ve} = +1$ if arc $e$ leaves node $v$, and $-1$ if it enters.
- $s_O = d$, $s_D = -d$, and every other node has $s_v = 0$.

**(c)(ii)** Compare with (b)(ii) as $k$ and $d$ increase:

- system cost against $d$;
- the number of streets used;
- maps of street flows.

**Expectations:**

- the route-restricted cost is always ≥ the link-variable cost, because the link version can use every route;
- the gap closes as $k$ grows, and widens at high $d$, when UE spreads over hundreds of routes (447 at $d = 1$ in a quick test).

A Lab 3 Q10(d)-style check is also worth doing: weight each arc by $a_e + b_e x_e$ and confirm that every used arc lies on a shortest path.
