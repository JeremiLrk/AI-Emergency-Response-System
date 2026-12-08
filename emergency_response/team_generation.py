"""Exact minimum-by-inclusion skill covers over already-routed responders."""

from collections import Counter
from functools import lru_cache

from .simulation_models import TeamMember


def minimal_teams(
    required_skills: frozenset[str], members: tuple[TeamMember, ...]
) -> tuple[tuple[TeamMember, ...], ...]:
    """Return all inclusion-minimal teams, ordered by their responder IDs.

    Members have already passed duty, availability, route and deadline checks.
    Different responder IDs are deliberately kept even when their skills match.
    """
    if not required_skills:
        raise ValueError("A team requires at least one skill")
    by_id = {member.responder_id: member for member in members}
    if len(by_id) != len(members):
        raise ValueError("A responder must appear at most once in the routed pool")
    pool = tuple(sorted((key, member.skills & required_skills) for key, member in by_id.items()))
    return tuple(tuple(by_id[key] for key in team)
                 for team in _minimal_covers(frozenset(required_skills), pool))


@lru_cache(maxsize=4096)
def _minimal_covers(required_skills, pool):
    contributions = dict(pool)
    providers = {
        skill: tuple(key for key, skills in pool if skill in skills)
        for skill in required_skills
    }
    if any(not ids for ids in providers.values()):
        return ()

    seen = set()
    teams = []

    def visit(selected):
        if selected in seen:
            return
        seen.add(selected)
        coverage = Counter(skill for key in selected for skill in contributions[key])
        # If a member is redundant now, adding more members cannot make them necessary.
        if any(not any(coverage[skill] == 1 for skill in contributions[key]) for key in selected):
            return
        missing = required_skills - coverage.keys()
        if not missing:
            teams.append(tuple(sorted(selected)))
            return
        skill = min(missing, key=lambda skill: (len(providers[skill]), skill))
        # A provider of an uncovered skill cannot already be in this team.
        for responder_id in providers[skill]:
            visit(selected | {responder_id})

    visit(frozenset())
    return tuple(sorted(teams))
