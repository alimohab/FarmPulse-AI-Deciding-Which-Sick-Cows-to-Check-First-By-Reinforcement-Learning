"""Safety guard: the last check before an action reaches the farm (notebook section 47-48).

Every vet call needs a person's approval, and only ``vet_limit`` vet calls go through per
review. When more cows ask for the vet, the guard keeps the sickest first (by priority
level) and, within a level, the cows where the agent is most sure the vet matters
(Q(vet) minus the best monitor Q). The rest become "monitor 6 h", so they are seen again soon.
"""
from .config import DAILY_VET_LIMIT, MONITOR_24H, MONITOR_6H, VET


class SafetyGuard:
    def __init__(self, vet_limit=DAILY_VET_LIMIT, approved=(VET, MONITOR_6H, MONITOR_24H), human_approves=None):
        self.vet_limit = vet_limit
        self.approved = set(approved)
        self.human_approves = human_approves or (lambda cow_id: True)

    def review(self, proposals):
        proposals = proposals.copy()
        proposals["final_action"] = proposals["proposed_action"].where(
            proposals["proposed_action"].isin(self.approved), MONITOR_6H)
        rank = ["level", "vet_advantage"] if "level" in proposals else ["vet_advantage"]
        vets = proposals[proposals["final_action"] == VET].sort_values(rank, ascending=False)
        over = vets.index[self.vet_limit:]
        proposals.loc[over, "final_action"] = MONITOR_6H
        proposals["needs_human_approval"] = proposals["final_action"] == VET
        refused = [i for i in proposals.index[proposals["needs_human_approval"]]
                   if not self.human_approves(proposals.at[i, "cow_id"])]
        proposals.loc[refused, "final_action"] = MONITOR_6H
        proposals["guard_changed"] = proposals["final_action"] != proposals["proposed_action"]
        return proposals
