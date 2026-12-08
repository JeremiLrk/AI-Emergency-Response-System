"""Fixtures used by the Assignment 2 test suite."""

from dataclasses import replace

from emergency_response.graph import Graph
from emergency_response.hmm import TrafficBelief
from emergency_response.loaders import load_scenario
from emergency_response.models import Incident, Node, Responder, Road
from emergency_response.project_paths import PROJECT_ROOT as ROOT
from emergency_response.routing import build_graph
from emergency_response.scripted import ScriptedDispatcher
from emergency_response.simulation import simulate
from emergency_response.simulation_models import AssignmentRequest
from emergency_response.traffic_routing import TrafficRouter


def incident(id="I", location="B", timestamp=0, deadline=100, treatment=2,
             capability="First aid"):
    """Build a small incident fixture.

    Parameters: id is unique string; location is destination; timestamp/deadline
        are absolute seconds; treatment is duration; capability is required skill.
    Preconditions: caller supplies nonnegative finite times and known labels/nodes.
    Postconditions: returns a frozen input record without modifying source data.
    """
    return Incident(id, location, "High", deadline, capability, timestamp, treatment)


def responder(id="R", location="A", ready=0, busy=False):
    """Build an ambulance fixture.

    Parameters: id/location identify responder/node; ready is initial remaining
        seconds; busy selects Busy versus Available input state.
    Preconditions: time nonnegative; Available implies zero (unless testing errors).
    Postconditions: returns frozen responder with First aid capability only.
    """
    return Responder(id, "Ambulance", location, frozenset({"First aid"}),
                     "Busy" if busy else "Available", ready)


def fixture(incidents, responders=None, edges=(("A", "B", 5), ("B", "A", 3))):
    """Build a three-node scenario/normal-cost graph for controlled mechanics.

    Parameters: incidents/responders are input record iterables; responders None
        creates one free ambulance; edges are source/target/travel-second triples.
    Preconditions: IDs/nodes/capabilities/times are appropriate for each test.
    Postconditions: returns (scenario, graph); replaces evidence with empty inputs
        rather than retaining unrelated Scenario1 references. No files are changed.
    """
    base = load_scenario(ROOT / "Part 1/Scenarios/Scenario1")
    s = replace(base,
        nodes=tuple(Node(n, n, 0, 0, "normal") for n in ("A", "B", "C")),
        roads=tuple(Road(a, b, seconds, 1, "main") for a, b, seconds in edges),
        responders=tuple(responders if responders is not None else [responder()]),
        incidents=tuple(incidents), road_reports=(), traffic_history={}, warnings=())
    return s, build_graph(s)


def scripted(s, graph, schedule, **options):
    """Execute one fresh scripted test run.

    Parameters: s/graph are fixture inputs; schedule maps times to (responder,incident)
        pairs; options are simulate keyword arguments such as strict_deadlines.
    Preconditions: script eligibility is checked by the simulator at dispatch.
    Postconditions: returns result or propagates invalid-dispatch errors; no CSP.
    """
    dispatcher = ScriptedDispatcher({time: tuple(AssignmentRequest(*pair) for pair in batch)
                                     for time, batch in schedule.items()})
    return simulate(s, graph, dispatcher, decision_times=dispatcher.decision_times, **options)


def entry(responder_id="R",incident_id="I",path=None,time=0):
    """Return a fresh assignment-format row for tests.

    Parameters: IDs, node path (default A->B), departure seconds.
    Preconditions: values appropriate to each good/bad case.
    Postconditions: fresh dict with the exact assignment keys; no I/O.
    """
    return {"responder_id":responder_id,"incident_id":incident_id,
            "path":["A","B"] if path is None else path,"time":time}


def network(arcs, **options):
    """Build directed fixture from (source,target,time,PHigh) rows.

    Parameters: arcs are unique edges; options configure TrafficRouter.
    Preconditions: valid finite costs/probabilities; speed1 makes normal time=cost.
    Postconditions: graph, roads, router; graph times remain independent of score.
    """
    roads = tuple(Road(a,b,t,1,"main") for a,b,t,p in arcs)
    graph = Graph({n for a,b,t,p in arcs for n in (a,b)})
    beliefs = {}
    for road, (_,_,_,p) in zip(roads, arcs):
        graph.add_edge(road.source, road.target, road.normal_seconds, road.id)
        beliefs[road.key] = TrafficBelief({"Low": 1-p,"Medium": 0.,"High": p}, 1)
    return graph, roads, TrafficRouter(roads, beliefs, **options)


class FakeSolver:
    """Minimal scripted status outcome; invalid value reads fail the tests.

    Parameters: cp is actual enum namespace; selected chooses every x or none;
        readable allows value access only for simulated feasible outcomes.
    Preconditions: tests use one pair so all-selected is compatible.
    Postconditions: records value reads, supplies deterministic status/bound/time.
    """
    def __init__(self, cp, *, selected=True, readable=True):
        """Set fake state; self receives cp enum namespace and boolean flags.

        Preconditions: used only by unit tests. Postconditions: zero value calls.
        """
        self.cp, self.selected, self.readable = cp, selected, readable
        self.value_calls = 0
        self.best_objective_bound = 1
        self.wall_time = 0

    def status_name(self, status):
        """Return enum name; self is fake and status is a CP-SAT status value.

        Preconditions: actual enum provided. Postconditions: string result only.
        """
        return {self.cp.OPTIMAL: "OPTIMAL", self.cp.FEASIBLE: "FEASIBLE",
                self.cp.UNKNOWN: "UNKNOWN", self.cp.INFEASIBLE: "INFEASIBLE",
                self.cp.MODEL_INVALID: "MODEL_INVALID"}[status]

    def value(self, variable):
        """Read one fake Boolean; variable is a model variable unused by this fake.

        Preconditions: readable must be True. Postconditions: counts access and
        returns 0/1, or raises if production code improperly reads UNKNOWN values.
        """
        if not self.readable:
            raise AssertionError("Read solver values without feasible solution")
        self.value_calls += 1
        return int(self.selected)
