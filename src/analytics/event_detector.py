"""
Pass and interception event detection.

Definitions
-----------
Pass        : Ball possession changes from player A → player B where A and B
              belong to the **same** team.

Interception: Ball possession changes from player A → player B where A and B
              belong to **different** teams.

Both definitions require confirmed possession (player_id ≠ NO_POSSESSION) on
both sides of the transition.

Algorithm
---------
We maintain a "previous holder" pointer that tracks the last frame with a
confirmed possession event.  When the current holder differs from the
previous holder, we look up both players' team IDs and classify the event.

Time Complexity  : O(N) — single linear scan
Space Complexity : O(N) for the output lists
"""

from __future__ import annotations

from typing import Dict, List

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Sentinel — no event occurred on this frame
NO_EVENT = -1


class EventDetector:
    """
    Detects passing and interception events from ball possession data.

    No parameters required — all logic is deterministic given the inputs.
    """

    def detect_passes(
        self,
        possession: List[int],
        team_assignments: List[Dict[int, int]],
    ) -> List[int]:
        """
        Return a per-frame pass indicator.

        Parameters
        ----------
        possession : List[int]
            Per-frame player_id with possession (-1 = no possession).
        team_assignments : List[Dict[int, int]]
            Per-frame mapping of player_id → team_id.

        Returns
        -------
        List[int]
            Per-frame value: 1 (Team 1 pass), 2 (Team 2 pass), or NO_EVENT.

        Notes
        -----
        A pass is recorded on the *receiving* frame (the frame where the new
        player first has possession).  This makes downstream cumulative counts
        intuitive — the count at frame T is exactly the number of passes
        completed up to and including frame T.
        """
        passes: List[int] = [NO_EVENT] * len(possession)
        prev_holder = -1
        prev_frame = -1

        for frame in range(1, len(possession)):
            if possession[frame - 1] != -1:
                prev_holder = possession[frame - 1]
                prev_frame = frame - 1

            current_holder = possession[frame]
            if (
                prev_holder != -1
                and current_holder != -1
                and prev_holder != current_holder
            ):
                prev_team = team_assignments[prev_frame].get(prev_holder, -1)
                curr_team = team_assignments[frame].get(current_holder, -1)

                if prev_team == curr_team and prev_team != -1:
                    passes[frame] = prev_team

        team1_passes = passes.count(1)
        team2_passes = passes.count(2)
        logger.info(
            "EventDetector: detected %d passes (Team 1: %d, Team 2: %d)",
            team1_passes + team2_passes, team1_passes, team2_passes,
        )
        return passes

    def detect_interceptions(
        self,
        possession: List[int],
        team_assignments: List[Dict[int, int]],
    ) -> List[int]:
        """
        Return a per-frame interception indicator.

        Parameters
        ----------
        possession : List[int]
            Per-frame player_id with possession (-1 = no possession).
        team_assignments : List[Dict[int, int]]
            Per-frame mapping of player_id → team_id.

        Returns
        -------
        List[int]
            Per-frame value: 1 (Team 1 intercepted), 2 (Team 2 intercepted),
            or NO_EVENT.

        Notes
        -----
        The interception is attributed to the *receiving* team (i.e. the team
        that gains the ball), not the team that lost it.
        """
        interceptions: List[int] = [NO_EVENT] * len(possession)
        prev_holder = -1
        prev_frame = -1

        for frame in range(1, len(possession)):
            if possession[frame - 1] != -1:
                prev_holder = possession[frame - 1]
                prev_frame = frame - 1

            current_holder = possession[frame]
            if (
                prev_holder != -1
                and current_holder != -1
                and prev_holder != current_holder
            ):
                prev_team = team_assignments[prev_frame].get(prev_holder, -1)
                curr_team = team_assignments[frame].get(current_holder, -1)

                if prev_team != curr_team and prev_team != -1 and curr_team != -1:
                    interceptions[frame] = curr_team

        t1 = interceptions.count(1)
        t2 = interceptions.count(2)
        logger.info(
            "EventDetector: detected %d interceptions (Team 1 gains: %d, Team 2 gains: %d)",
            t1 + t2, t1, t2,
        )
        return interceptions
