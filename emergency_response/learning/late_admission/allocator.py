"""Fixed policies for optional late dispatch, with CP-SAT feasibility."""

from dataclasses import dataclass, replace
from math import fsum
from time import monotonic
from types import MappingProxyType

from ...allocation import (PRIORITY_ORDER, AllocationDiagnostic, CspTeamAllocator, SolvePhase,
                         TeamAllocationResult, _valid_seconds)
from ...simulation import simulate_teams
from ...simulation_models import TeamCandidate

ACTIONS = ("preserve", "accept_one", "accept")


@dataclass(frozen=True)
class LateAdmissionPortfolio:
    """Alternative complete batches, available only in the current decision."""

    preserve: tuple[TeamCandidate, ...]
    accept: tuple[TeamCandidate, ...] | None
    accept_one: tuple[TeamCandidate, ...] | None
    anchor: AllocationDiagnostic
    optional: AllocationDiagnostic | None
    residual_candidates: int

    @property
    def extra_teams(self) -> int:
        return len(self.accept) - len(self.preserve) if self.accept is not None else 0

    @property
    def work_used(self) -> float:
        return fsum(phase.deterministic_work for phase in self.phases)

    @property
    def phases(self) -> tuple[SolvePhase, ...]:
        return self.anchor.phases + (self.optional.phases if self.optional else ())

    @property
    def distinct_actions(self) -> int:
        return len(self.available_actions())

    def available_actions(self):
        """Return the current distinct batches, in stable tie-breaking order."""
        actions = {"preserve": self.preserve}
        if self.accept_one is not None:
            actions["accept_one"] = self.accept_one
        if self.accept is not None and self.accept != self.accept_one:
            actions["accept"] = self.accept
        return actions


@dataclass(frozen=True)
class LateAdmissionDecision:
    """Compact measurements without retaining the team's candidate routes."""

    time: float
    selected_action: str
    extra_teams: int
    distinct_actions: int
    residual_candidates: int
    anchor_status: str
    optional_status: str | None
    optional_budget_unavailable: bool
    work_used: float
    selected_optimal: bool
    overrunning_phases: int
    max_phase_overrun: float


class LateAdmissionAllocator(CspTeamAllocator):
    """Protect an on-time CP-SAT batch, then offer a late extension if possible."""

    def __init__(self, policy, *, deterministic_work_limit=1.0, preview_full_portfolio=True,
                 chooser=None, optional_work_limit=None, memo=None):
        """Preview all choices, or only those needed by the fixed policy."""
        if policy not in ACTIONS:
            raise ValueError("Late admission policy must be 'preserve', 'accept_one' or 'accept'")
        if deterministic_work_limit is None:
            raise ValueError("Late admission requires a shared deterministic work limit")
        if not preview_full_portfolio and (policy == "accept" or chooser is not None):
            raise ValueError("This policy requires the full portfolio")
        if chooser is not None and not callable(chooser):
            raise ValueError("The late admission chooser must be callable")
        if optional_work_limit is not None and not _valid_seconds(optional_work_limit):
            raise ValueError("The optional work limit must be finite and nonnegative")
        super().__init__(deterministic_work_limit=deterministic_work_limit, memo=memo)
        self.policy = policy
        self.preview_full_portfolio = preview_full_portfolio
        self.chooser = chooser
        self.optional_work_limit = optional_work_limit
        self.late_admission_decisions: list[LateAdmissionDecision] = []

    def _solve_subset(self, prepared, indices, *, strict, work_used=0.0, work_ceiling=None):
        options = tuple(prepared._problem.options[i] for i in indices)
        incidents = {option.incident_id for option in options}
        problem = replace(
            prepared._problem, strict_deadlines=strict, options=options,
            pending_priorities=tuple(pair for pair in prepared._problem.pending_priorities
                                     if pair[0] in incidents),
        )
        selected, diagnostic = self._solve(
            problem, monotonic(), retain_diagnostics=False, deterministic_work_used=work_used,
            deterministic_work_ceiling=work_ceiling)
        return tuple(prepared.teams[indices[i]] for i in selected), diagnostic

    def build_portfolio(self, snapshot, candidates, *, decision_scope=None) -> LateAdmissionPortfolio:
        prepared = self.prepare(snapshot, candidates, decision_scope=decision_scope)
        return self._build_prepared_portfolio(prepared)

    def _build_prepared_portfolio(self, prepared):
        scope = prepared._decision_scope
        if scope is not None:
            scope.require_active()
        if prepared._problem.strict_deadlines:
            raise ValueError("Late admission choices require an allow-late snapshot")
        on_time = tuple(i for i, team in enumerate(prepared.teams) if team.on_time)
        anchor, anchor_diagnostic = self._solve_subset(prepared, on_time, strict=True)
        if not self.preview_full_portfolio and self.policy == "preserve":
            return LateAdmissionPortfolio(anchor, None, None, anchor_diagnostic, None, 0)
        used = {member.responder_id for team in anchor for member in team.members}
        covered = {team.incident_id for team in anchor}
        late = tuple(i for i, team in enumerate(prepared.teams)
                     if not team.on_time and team.incident_id not in covered
                     and all(member.responder_id not in used for member in team.members))
        if not late or anchor_diagnostic.fallback_reason == "no_incumbent_available":
            # Do not offer optional work if the on-time solve found no incumbent.
            return LateAdmissionPortfolio(anchor, None, None, anchor_diagnostic, None, len(late))
        priority = dict(prepared._problem.pending_priorities)
        one = min((prepared.teams[i] for i in late), key=lambda team: (
            PRIORITY_ORDER.index(priority[team.incident_id]),
            len(team.members) * team.occupation_time, team.response_time,
        ))
        if not self.preview_full_portfolio:
            return LateAdmissionPortfolio(anchor, None, anchor + (one,), anchor_diagnostic, None, len(late))
        spent = fsum(phase.deterministic_work for phase in anchor_diagnostic.phases)
        ceiling = None if self.optional_work_limit is None else spent + self.optional_work_limit
        extra, optional = self._solve_subset(prepared, late, strict=False, work_used=spent,
                                             work_ceiling=ceiling)
        return LateAdmissionPortfolio(anchor, anchor + extra if extra else None, anchor + (one,),
                                      anchor_diagnostic, optional, len(late))

    def _portfolio_diagnostic(self, options, candidate_count, assigned_count):
        stages = [("on_time_anchor", options.anchor)]
        if options.optional is not None:
            stages.append(("late_extension", options.optional))
        incomplete = next((stage for _, stage in stages if not stage.lexicographic_optimal), None)
        # Proof here is about the solved subproblems and fixed anchor, not an
        # unrestricted allow-late optimum.
        status = incomplete.status if incomplete is not None else stages[-1][1].status
        reason = None if incomplete is None else incomplete.fallback_reason
        if reason == "no_incumbent_available" and options.preserve:
            reason = "previous_incumbent_retained"
        return AllocationDiagnostic(
            options.anchor.time, candidate_count,
            tuple(replace(phase, name=f"{prefix}/{phase.name}")
                  for prefix, stage in stages for phase in stage.phases),
            status, incomplete is None, assigned_count, reason,
            fsum(stage.model_build_seconds for _, stage in stages),
            tuple(f"{prefix}/{phase}" for prefix, stage in stages for phase in stage.unattempted_phases),
        )

    def _solve_prepared(self, prepared, started) -> TeamAllocationResult:
        # Both base-class entry points dispatch here. The budget starts fresh for each portfolio.
        options = self._build_prepared_portfolio(prepared)
        if self.chooser is None:
            selected = getattr(options, self.policy)
            action = self.policy if selected is not None else "preserve"
            selected = options.preserve if selected is None else selected
        else:
            available = options.available_actions()
            if prepared._snapshot is None:
                raise ValueError("The chooser needs a prepared decision snapshot")
            action = self.chooser(prepared._snapshot, MappingProxyType(available))
            if action not in available:
                raise ValueError("Chooser selected an unavailable late admission action")
            selected = available[action]
        offered = options.accept or options.accept_one or options.preserve
        portfolio = self._portfolio_diagnostic(options, len(prepared.teams), len(offered))
        diagnostic = options.anchor
        if action == "accept":
            diagnostic = replace(portfolio, candidate_count=options.anchor.candidate_count + options.residual_candidates)
        elif action == "accept_one":
            # The best single team is found exactly by scanning the eligible residual pool.
            diagnostic = replace(options.anchor, assigned_count=len(selected),
                                 candidate_count=options.anchor.candidate_count + options.residual_candidates,
                                 status="OPTIMAL" if options.anchor.lexicographic_optimal else options.anchor.status)
        scope = prepared._decision_scope
        if scope is None or scope.retain_diagnostics:
            self.diagnostics.append(diagnostic)
            unavailable = (self.preview_full_portfolio and options.residual_candidates > 0 and options.accept is None
                           and not portfolio.lexicographic_optimal)
            overruns = tuple(phase.work_overrun for phase in options.phases)
            self.late_admission_decisions.append(LateAdmissionDecision(
                options.anchor.time, action, options.extra_teams, options.distinct_actions,
                options.residual_candidates, options.anchor.status,
                options.optional.status if options.optional is not None else None,
                unavailable, options.work_used, diagnostic.lexicographic_optimal,
                sum(excess > 1e-9 for excess in overruns), max(overruns, default=0.0),
            ))
        return TeamAllocationResult(selected, diagnostic, scope, portfolio)


def simulate_late_admission(scenario, graph, allocator, *, route_planner=None, reporting="report",
                            episode_observer=None):
    """Run a fixed policy with deadline-aware routing inside the shared simulator."""
    return simulate_teams(scenario, graph, allocator, strict_deadlines=False,
                          route_planner=route_planner, reporting=reporting,
                          prefer_on_time_routes=True, episode_observer=episode_observer,
                          on_time_candidates_only=(isinstance(allocator, LateAdmissionAllocator)
                                                   and allocator.policy == "preserve"
                                                   and not allocator.preview_full_portfolio))
