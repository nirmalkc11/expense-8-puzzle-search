import sys
import argparse
from collections import deque
import heapq
from datetime import datetime
import re

# -------------------- Input Reader --------------------
def read_grid(path: str) -> tuple:
    """Read a 3x3 grid of numbers with optional 'END' line. Returns a 9-tuple 0..8."""
    nums = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.upper().startswith("END"):
                break
            for tok in re.findall(r"-?\d+", s):
                nums.append(int(tok))
    if len(nums) != 9 or set(nums) != set(range(9)):
        raise ValueError(f"{path}: must contain each number 0..8 exactly once. Got: {nums}")
    return tuple(nums)

# -------------------- Heuristic --------------------
def build_goal_index(goal: tuple) -> dict:
    return {tile: (i // 3, i % 3) for i, tile in enumerate(goal)}

def weighted_manhattan(state: tuple, goal_index: dict) -> int:
    total = 0
    for i, t in enumerate(state):
        if t == 0:
            continue
        r, c = divmod(i, 3)
        gr, gc = goal_index[t]
        total += t * (abs(r - gr) + abs(c - gc))
    return total

# -------------------- Moves --------------------
DIRS = {"Up": -3, "Down": 3, "Left": -1, "Right": 1}
OPPOSITE = {"Up": "Down", "Down": "Up", "Left": "Right", "Right": "Left"}

def successors(state: tuple):
    """Yield (next_state, action_str, move_cost) for sliding a neighboring tile into blank."""
    z = state.index(0)
    zr, zc = divmod(z, 3)
    for dname, delta in DIRS.items():
        nr = zr + (-1 if dname == "Up" else 1 if dname == "Down" else 0)
        nc = zc + (-1 if dname == "Left" else 1 if dname == "Right" else 0)
        if not (0 <= nr < 3 and 0 <= nc < 3):
            continue
        nidx = z + delta
        if dname in ("Left", "Right") and (z // 3) != (nidx // 3):
            continue
        tile = state[nidx]
        lst = list(state)
        lst[z], lst[nidx] = lst[nidx], lst[z]
        next_state = tuple(lst)
        action = f"Move {tile} {OPPOSITE[dname]}"
        cost = tile
        yield next_state, action, cost

# -------------------- Node --------------------
class Node:
    __slots__ = ("state", "parent", "action", "g", "depth")
    def __init__(self, state, parent=None, action=None, g=0, depth=0):
        self.state = state
        self.parent = parent
        self.action = action
        self.g = g
        self.depth = depth

def reconstruct_path(node: "Node"):
    steps = []
    while node and node.action is not None:
        steps.append(node.action)
        node = node.parent
    return list(reversed(steps))

# -------------------- Trace Logger --------------------
class TraceLogger:
    def __init__(self, enabled=False, method=""):
        self.enabled = enabled
        self.method = method
        self.lines = []
        self.goal_index = None
        self.iteration = 0

    def set_goal(self, goal):
        self.goal_index = build_goal_index(goal)

    # --- formatting helpers ---
    def fmt_grid(self, s: tuple) -> str:
        return f"[[{s[0]}, {s[1]}, {s[2]}], [{s[3]}, {s[4]}, {s[5]}], [{s[6]}, {s[7]}, {s[8]}]]"

    def node_summary(self, node: Node, include_parent_pointer=True) -> str:
        state_str = self.fmt_grid(node.state)
        act = "{Start}" if node.action is None else f"{{{node.action}}}"
        g = node.g
        d = node.depth
        # f(n) only for a* and greedy
        if self.method == "a*":
            h = weighted_manhattan(node.state, self.goal_index) if self.goal_index else 0
            f = g + h
            base = f"< state = {state_str}, action = {act} g(n) = {g}, d = {d}, f(n) = {f}"
        elif self.method == "greedy":
            h = weighted_manhattan(node.state, self.goal_index) if self.goal_index else 0
            base = f"< state = {state_str}, action = {act} g(n) = {g}, d = {d}, f(n) = {h}"
        else:
            base = f"< state = {state_str}, action = {act} g(n) = {g}, d = {d}"

        if include_parent_pointer:
            if node.parent is None:
                parent_str = "Pointer to {None}"
            else:
                # shallow parent preview (no recursive parent)
                p_state = self.fmt_grid(node.parent.state)
                p_act = "{Start}" if node.parent.action is None else f"{{{node.parent.action}}}"
                pg = node.parent.g
                pd = node.parent.depth
                if self.method == "a*":
                    ph = weighted_manhattan(node.parent.state, self.goal_index) if self.goal_index else 0
                    pf = pg + ph
                    parent_node_str = f"< state = {p_state}, action = {p_act} g(n) = {pg}, d = {pd}, f(n) = {pf}, Parent = Pointer to {{None}} >"
                elif self.method == "greedy":
                    ph = weighted_manhattan(node.parent.state, self.goal_index) if self.goal_index else 0
                    parent_node_str = f"< state = {p_state}, action = {p_act} g(n) = {pg}, d = {pd}, f(n) = {ph}, Parent = Pointer to {{None}} >"
                else:
                    parent_node_str = f"< state = {p_state}, action = {p_act} g(n) = {pg}, d = {pd}, Parent = Pointer to {{None}} >"
                parent_str = f"Pointer to {{{parent_node_str}}}"
            return base + f", Parent = {parent_str} >"
        else:
            return base + " >"

    def list_fringe_nodes(self, fringe_nodes):
        out = ["\tFringe: ["]
        for n in fringe_nodes:
            out.append(f"\t\t{self.node_summary(n)}")
        out.append("\t]")
        return out

    def list_closed_states(self, closed_states):
        out = ["\tClosed: ["]
        for s in closed_states:
            out.append(f"\t\t{self.fmt_grid(s)}")
        out.append("\t]")
        return out

    # --- public API ---
    def log_initial(self, argv_list, start_node, closed_states, fringe_nodes, stats):
        if not self.enabled: return
        self.lines.append(f"Command-Line Arguments : {argv_list}")
        self.lines.append("After Initialization")
        self.lines.extend(self.list_closed_states(closed_states))
        self.lines.append("\tFringe: [")
        self.lines.append(f"\t\t{self.node_summary(start_node)}")
        self.lines.append("\t]")
        self.lines.append(f"\tNodes Popped: {stats['popped']}")
        self.lines.append(f"\tNodes Expanded: {stats['expanded']}")
        self.lines.append(f"\tNodes Generated: {stats['generated']}")
        self.lines.append(f"\tMax Fringe Size: {stats['max_fringe']}")

    def log_running_header(self, method_name):
        if not self.enabled: return
        self.lines.append(f"Running {method_name}")

    def log_expansion(self, current_node, successors_nodes, closed_states, fringe_nodes, stats):
        if not self.enabled: return
        self.lines.append(f"Generating successors to {self.node_summary(current_node)}:")
        self.lines.append(f"\t{len(successors_nodes)} successors generated")
        self.lines.extend(self.list_closed_states(closed_states))
        self.lines.extend(self.list_fringe_nodes(fringe_nodes))
        self.lines.append(f"\tNodes Popped: {stats['popped']}")
        self.lines.append(f"\tNodes Expanded: {stats['expanded']}")
        self.lines.append(f"\tNodes Generated: {stats['generated']}")
        self.lines.append(f"\tMax Fringe Size: {stats['max_fringe']}")

    def log_ids_iteration_break(self, new_depth):
        if not self.enabled: return
        self.lines.append(f"=== IDS increasing depth to {new_depth} ===")

    def write_file(self):
        if not self.enabled: return None
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = f"trace-{ts}.txt"
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines))
        return path

# -------------------- Searches -------------------
def bfs(start, goal, tracer: TraceLogger):
    start_node = Node(start)
    frontier = deque([start_node])
    closed = set()
    popped = expanded = 0
    generated = 1
    max_fringe = 1

    tracer.log_initial(sys.argv[1:], start_node, closed, list(frontier), {
        "popped": popped, "expanded": expanded, "generated": generated, "max_fringe": max_fringe})
    tracer.log_running_header("bfs")

    while frontier:
        node = frontier.popleft()
        popped += 1
        if node.state in closed:
            # no successors logged if we skip
            tracer.log_expansion(node, [], closed, list(frontier), {
                "popped": popped, "expanded": expanded, "generated": generated, "max_fringe": max_fringe})
            continue
        closed.add(node.state)
        if node.state == goal:
            return node, dict(popped=popped, expanded=expanded, generated=generated, max_fringe=max_fringe)

        expanded += 1
        children = []
        for ns, action, cost in successors(node.state):
            generated += 1
            child = Node(ns, node, action, node.g + cost, node.depth + 1)
            frontier.append(child)
            children.append(child)
        max_fringe = max(max_fringe, len(frontier))
        tracer.log_expansion(node, children, closed, list(frontier), {
            "popped": popped, "expanded": expanded, "generated": generated, "max_fringe": max_fringe})

    return None, dict(popped=popped, expanded=expanded, generated=generated, max_fringe=max_fringe)

def ucs(start, goal, tracer: TraceLogger):
    counter = 0
    frontier = []
    start_node = Node(start)
    heapq.heappush(frontier, (0, counter, start_node))
    best_g = {}
    popped = expanded = 0
    generated = 1
    max_fringe = 1

    tracer.log_initial(sys.argv[1:], start_node, set(best_g.keys()), [start_node], {
        "popped": popped, "expanded": expanded, "generated": generated, "max_fringe": max_fringe})
    tracer.log_running_header("ucs")

    while frontier:
        g, _, node = heapq.heappop(frontier)
        popped += 1
        # skip dominated
        if node.state in best_g and g > best_g[node.state]:
            tracer.log_expansion(node, [], set(best_g.keys()), [t[2] for t in frontier], {
                "popped": popped, "expanded": expanded, "generated": generated, "max_fringe": max_fringe})
            continue
        best_g[node.state] = g
        if node.state == goal:
            return node, dict(popped=popped, expanded=expanded, generated=generated, max_fringe=max_fringe)

        expanded += 1
        children = []
        for ns, action, cost in successors(node.state):
            generated += 1
            ng = node.g + cost
            counter += 1
            child = Node(ns, node, action, ng, node.depth + 1)
            heapq.heappush(frontier, (ng, counter, child))
            children.append(child)
        max_fringe = max(max_fringe, len(frontier))
        tracer.log_expansion(node, children, set(best_g.keys()), [t[2] for t in frontier], {
            "popped": popped, "expanded": expanded, "generated": generated, "max_fringe": max_fringe})

    return None, dict(popped=popped, expanded=expanded, generated=generated, max_fringe=max_fringe)

def astar(start, goal, tracer: TraceLogger):
    goal_index = build_goal_index(goal)
    counter = 0
    frontier = []
    start_node = Node(start)
    h0 = weighted_manhattan(start, goal_index)
    heapq.heappush(frontier, (h0, counter, start_node))
    best_g = {}
    popped = expanded = 0
    generated = 1
    max_fringe = 1

    tracer.log_initial(sys.argv[1:], start_node, set(best_g.keys()), [start_node], {
        "popped": popped, "expanded": expanded, "generated": generated, "max_fringe": max_fringe})
    tracer.log_running_header("a*")

    while frontier:
        f, _, node = heapq.heappop(frontier)
        popped += 1
        if node.state in best_g and node.g > best_g[node.state]:
            tracer.log_expansion(node, [], set(best_g.keys()), [t[2] for t in frontier], {
                "popped": popped, "expanded": expanded, "generated": generated, "max_fringe": max_fringe})
            continue
        best_g[node.state] = node.g
        if node.state == goal:
            return node, dict(popped=popped, expanded=expanded, generated=generated, max_fringe=max_fringe)

        expanded += 1
        children = []
        for ns, action, cost in successors(node.state):
            generated += 1
            ng = node.g + cost
            counter += 1
            h = weighted_manhattan(ns, goal_index)
            child = Node(ns, node, action, ng, node.depth + 1)
            heapq.heappush(frontier, (ng + h, counter, child))
            children.append(child)
        max_fringe = max(max_fringe, len(frontier))
        tracer.log_expansion(node, children, set(best_g.keys()), [t[2] for t in frontier], {
            "popped": popped, "expanded": expanded, "generated": generated, "max_fringe": max_fringe})

    return None, dict(popped=popped, expanded=expanded, generated=generated, max_fringe=max_fringe)

def greedy(start, goal, tracer: TraceLogger):
    goal_index = build_goal_index(goal)
    counter = 0
    frontier = []
    start_node = Node(start)
    h0 = weighted_manhattan(start, goal_index)
    heapq.heappush(frontier, (h0, counter, start_node))
    closed = set()
    popped = expanded = 0
    generated = 1
    max_fringe = 1

    tracer.log_initial(sys.argv[1:], start_node, closed, [start_node], {
        "popped": popped, "expanded": expanded, "generated": generated, "max_fringe": max_fringe})
    tracer.log_running_header("greedy")

    while frontier:
        h, _, node = heapq.heappop(frontier)
        popped += 1
        if node.state in closed:
            tracer.log_expansion(node, [], closed, [t[2] for t in frontier], {
                "popped": popped, "expanded": expanded, "generated": generated, "max_fringe": max_fringe})
            continue
        closed.add(node.state)
        if node.state == goal:
            return node, dict(popped=popped, expanded=expanded, generated=generated, max_fringe=max_fringe)

        expanded += 1
        children = []
        for ns, action, cost in successors(node.state):
            generated += 1
            counter += 1
            hn = weighted_manhattan(ns, goal_index)
            child = Node(ns, node, action, node.g + cost, node.depth + 1)
            heapq.heappush(frontier, (hn, counter, child))
            children.append(child)
        max_fringe = max(max_fringe, len(frontier))
        tracer.log_expansion(node, children, closed, [t[2] for t in frontier], {
            "popped": popped, "expanded": expanded, "generated": generated, "max_fringe": max_fringe})

    return None, dict(popped=popped, expanded=expanded, generated=generated, max_fringe=max_fringe)

def dfs(start, goal, tracer: TraceLogger):
    stack = [Node(start)]
    closed = set()
    popped = expanded = 0
    generated = 1
    max_fringe = 1

    tracer.log_initial(sys.argv[1:], stack[0], closed, list(stack), {
        "popped": popped, "expanded": expanded, "generated": generated, "max_fringe": max_fringe})
    tracer.log_running_header("dfs")

    while stack:
        node = stack.pop()
        popped += 1
        if node.state in closed:
            tracer.log_expansion(node, [], closed, list(stack), {
                "popped": popped, "expanded": expanded, "generated": generated, "max_fringe": max_fringe})
            continue
        closed.add(node.state)
        if node.state == goal:
            return node, dict(popped=popped, expanded=expanded, generated=generated, max_fringe=max_fringe)

        expanded += 1
        children_all = list(successors(node.state))
        children = []
        # push in reverse for standard DFS ordering
        for ns, action, cost in reversed(children_all):
            generated += 1
            child = Node(ns, node, action, node.g + cost, node.depth + 1)
            stack.append(child)
            children.append(child)
        max_fringe = max(max_fringe, len(stack))
        tracer.log_expansion(node, children, closed, list(stack), {
            "popped": popped, "expanded": expanded, "generated": generated, "max_fringe": max_fringe})

    return None, dict(popped=popped, expanded=expanded, generated=generated, max_fringe=max_fringe)

def dls_search(start, goal, limit, tracer: TraceLogger):
    """Depth-Limited Search core (used by DLS and IDS iterations)."""
    stack = [Node(start)]
    closed = set()
    popped = expanded = 0
    generated = 1
    max_fringe = 1

    # Initial
    tracer.log_initial(sys.argv[1:], stack[0], closed, list(stack), {
        "popped": popped, "expanded": expanded, "generated": generated, "max_fringe": max_fringe})
    tracer.log_running_header(f"dls (limit={limit})")

    while stack:
        node = stack.pop()
        popped += 1
        if node.state in closed and node.depth <= limit:
            tracer.log_expansion(node, [], closed, list(stack), {
                "popped": popped, "expanded": expanded, "generated": generated, "max_fringe": max_fringe})
            continue
        closed.add(node.state)
        if node.state == goal:
            return node, dict(popped=popped, expanded=expanded, generated=generated, max_fringe=max_fringe, cutoff=False)

        if node.depth < limit:
            expanded += 1
            children_all = list(successors(node.state))
            children = []
            for ns, action, cost in reversed(children_all):
                generated += 1
                child = Node(ns, node, action, node.g + cost, node.depth + 1)
                stack.append(child)
                children.append(child)
            max_fringe = max(max_fringe, len(stack))
            tracer.log_expansion(node, children, closed, list(stack), {
                "popped": popped, "expanded": expanded, "generated": generated, "max_fringe": max_fringe})
        else:
            # depth limit reached: still log the expansion attempt (0 successors)
            tracer.log_expansion(node, [], closed, list(stack), {
                "popped": popped, "expanded": expanded, "generated": generated, "max_fringe": max_fringe})

    return None, dict(popped=popped, expanded=expanded, generated=generated, max_fringe=max_fringe, cutoff=True)

def dls(start, goal, tracer: TraceLogger, depth_limit: int):
    node, stats = dls_search(start, goal, depth_limit, tracer)
    # normalize stats for printout
    return node, {k: v for k, v in stats.items() if k in ("popped","expanded","generated","max_fringe")}

def ids(start, goal, tracer: TraceLogger):
    depth = 0
    total = {"popped": 0, "expanded": 0, "generated": 0, "max_fringe": 0}
    while True:
        node, stats = dls_search(start, goal, depth, tracer)
        total["popped"] += stats["popped"]
        total["expanded"] += stats["expanded"]
        total["generated"] += stats["generated"]
        total["max_fringe"] = max(total["max_fringe"], stats["max_fringe"])
        if node is not None:
            return node, total
        if not stats.get("cutoff", False):
            return None, total
        depth += 1
        tracer.log_ids_iteration_break(depth)

# -------------------- Main --------------------
def main():
    parser = argparse.ArgumentParser(description="Expense 8 Puzzle (professor-style trace)")
    parser.add_argument("start_file", type=str)
    parser.add_argument("goal_file", type=str)
    parser.add_argument("method", nargs="?", default="a*", choices=["bfs","ucs","dfs","dls","ids","greedy","a*"])
    parser.add_argument("-d","--dump", action="store_true", help="Dump search trace to file")
    args = parser.parse_args()

    start = read_grid(args.start_file)
    goal = read_grid(args.goal_file)
    tracer = TraceLogger(enabled=args.dump, method=args.method)
    tracer.set_goal(goal)

    if args.method == "bfs":
        node, stats = bfs(start, goal, tracer)
    elif args.method == "ucs":
        node, stats = ucs(start, goal, tracer)
    elif args.method == "dfs":
        node, stats = dfs(start, goal, tracer)
    elif args.method == "dls":
        try:
            depth_limit = int(input("Enter depth limit for DLS: ").strip())
        except Exception:
            print("Invalid depth limit.", file=sys.stderr)
            sys.exit(2)
        node, stats = dls(start, goal, tracer, depth_limit)
    elif args.method == "ids":
        node, stats = ids(start, goal, tracer)
    elif args.method == "greedy":
        node, stats = greedy(start, goal, tracer)
    else:  # a*
        node, stats = astar(start, goal, tracer)

    trace_path = tracer.write_file()

    if node is None:
        print(f"Nodes Popped: {stats['popped']}")
        print(f"Nodes Expanded: {stats['expanded']}")
        print(f"Nodes Generated: {stats['generated']}")
        print(f"Max Fringe Size: {stats['max_fringe']}")
        print("No solution found.")
        if trace_path:
            print(f"Trace written to: {trace_path}")
        sys.exit(1)

    steps = reconstruct_path(node)
    print(f"Nodes Popped: {stats['popped']}")
    print(f"Nodes Expanded: {stats['expanded']}")
    print(f"Nodes Generated: {stats['generated']}")
    print(f"Max Fringe Size: {stats['max_fringe']}")
    print(f"Solution Found at depth {len(steps)} with cost of {node.g}.")
    print("Steps:")
    for s in steps:
        print(f"\t{s}")
    if trace_path:
        print(f"\nTrace written to: {trace_path}")

if __name__ == "__main__":
    main()
