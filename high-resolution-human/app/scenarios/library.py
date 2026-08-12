"""Static scenario bank: the 20-question initial interview (spec section 39)
plus a value-collision calibration/validation/hidden_test/out_of_domain_test
bank (sections 7, 12, 13).

All ids are stable and human-chosen (not uuid4) so the bank can be
re-seeded into the database idempotently on every startup -- see
app/database/repository.py.upsert_scenario.

In-domain vs out-of-domain split (section 13): calibration, validation, and
hidden_test scenarios are drawn from WORK / MONEY / FRIENDSHIP / DAILY.
out_of_domain_test scenarios are drawn from domains never used for
calibration (ROMANTIC_CONFLICT, CAREGIVING, RELOCATION, ETHICAL_DILEMMA,
LIFE_DESIGN), so any transfer measured there reflects genuine generalization
of the learned dimension rather than memorization of a domain.
"""

from __future__ import annotations

from itertools import cycle

from app.constants import CORE_DIMENSIONS
from app.models.enums import Domain, SplitType
from app.models.scenario import Scenario

# ---------------------------------------------------------------------------
# Interview (section 39): 15 verbatim spec questions + 5 in the same style,
# added to reach the spec's "~20 high-information questions" target.
# ---------------------------------------------------------------------------

_INTERVIEW_PROMPTS: list[str] = [
    "Describe a situation in which you disagreed with a rule but followed it anyway.",
    "Describe a situation in which you ignored a rule because you believed it was counterproductive.",
    "Someone repeatedly changes plans at short notice. What determines whether this bothers you?",
    "A collaborator makes a decision you believe is inefficient. How do you respond?",
    "You receive a highly attractive opportunity that creates a serious inconvenience for someone close to you. What factors determine your decision?",
    "Someone you care about is upset and asks to be left alone. What do you actually do?",
    "When honesty and kindness conflict, how do you decide?",
    "When a group chooses a solution you believe is clearly inferior, what do you do next?",
    "What behaviors cause you to lose respect for someone?",
    "What kinds of people tend to hold your attention?",
    "When overwhelmed, how does your behavior change?",
    "Which experience is most difficult for you: loss of autonomy, uncertainty, unfairness, social rejection, being misunderstood, or being unable to control an important outcome?",
    "When you realize that someone has misunderstood your intentions, what determines whether you correct them?",
    "How do you respond when someone close to you wants substantially more contact than you do?",
    "How do you respond when someone close to you wants substantially less contact than you do?",
    "Describe a time you had to choose between being honest and being kind. What did you do, and why?",
    "Describe a time your personal freedom conflicted with someone else's need for predictability. What did you do?",
    "Describe a decision where you had to choose between a stable, secure option and a riskier one with more upside. What did you decide, and why?",
    "Describe a time you noticed something felt unfair, even though changing it would have created friction. What did you do?",
    "Describe a time you had to make an important decision without enough information to be sure you were right. What did you do?",
]


def get_interview_questions() -> list[Scenario]:
    """Each question is tagged with one core dimension, round-robin.

    This isn't in the original spec wording, but it makes the interview
    stage produce genuine multi-dimensional signal (rather than everything
    landing on a single dimension) and lets the Calibration Lab UI reuse the
    same "which dimension does this touch" affordance for both the interview
    and later calibration rounds -- see ui/streamlit_app.py.
    """
    dims = cycle(CORE_DIMENSIONS)
    return [
        Scenario(
            id=f"interview_{i:02d}",
            prompt=prompt,
            domain=Domain.GENERAL,
            split=SplitType.CALIBRATION,
            is_interview_question=True,
            targets_hypotheses=[next(dims)],
            ask_why=True,
        )
        for i, prompt in enumerate(_INTERVIEW_PROMPTS, start=1)
    ]


# ---------------------------------------------------------------------------
# Value-collision scenario bank, organized per core dimension.
# Each entry: (id_suffix, prompt, domain, split, tradeoffs)
# ---------------------------------------------------------------------------

_BANK: dict[str, list[tuple[str, str, Domain, SplitType, list[str]]]] = {
    "autonomy_preference": [
        (
            "calib_1",
            "A new role would let you set your own schedule and work independently, "
            "but your current manager relies on your predictable presence to plan the "
            "team's day. What would you actually do?",
            Domain.WORK,
            SplitType.CALIBRATION,
            ["autonomy_vs_loyalty"],
        ),
        (
            "calib_2",
            "You've made weekend plans that would let you spend the day exactly as you "
            "want. A close friend asks you to change your plans to join a group outing "
            "instead. What do you actually do?",
            Domain.DAILY,
            SplitType.CALIBRATION,
            ["individual_freedom_vs_shared_predictability"],
        ),
        (
            "val",
            "A friend group wants to lock in a fixed weekly routine together. You'd "
            "prefer to decide spontaneously each week. What do you actually do?",
            Domain.FRIENDSHIP,
            SplitType.VALIDATION,
            ["autonomy_vs_shared_predictability"],
        ),
        (
            "test",
            "You could take a solo freelance project that pays well and lets you work "
            "entirely on your own terms, but it means declining a joint venture a "
            "colleague was counting on you for. What do you actually do?",
            Domain.MONEY,
            SplitType.HIDDEN_TEST,
            ["autonomy_vs_loyalty"],
        ),
        (
            "ood",
            "You receive an excellent job offer in another city that would "
            "significantly expand your independence. Accepting would disrupt plans a "
            "partner or family member made assuming you'd stay. What would you "
            "actually do?",
            Domain.RELOCATION,
            SplitType.OUT_OF_DOMAIN_TEST,
            ["autonomy_vs_loyalty"],
        ),
    ],
    "fairness_sensitivity": [
        (
            "calib_1",
            "A project succeeds mainly because of your work, but public credit goes "
            "evenly to the whole team. What do you actually do?",
            Domain.WORK,
            SplitType.CALIBRATION,
            ["fairness_vs_harmony"],
        ),
        (
            "calib_2",
            "You and a friend split an expense, but you realize afterward that a "
            "calculation error left you paying noticeably more. What do you actually do?",
            Domain.MONEY,
            SplitType.CALIBRATION,
            ["fairness_vs_harmony"],
        ),
        (
            "val",
            "In your friend group, one person consistently gets more support than "
            "others facing similar struggles. What do you actually do?",
            Domain.FRIENDSHIP,
            SplitType.VALIDATION,
            ["fairness_vs_harmony"],
        ),
        (
            "test",
            "Household chores are split unevenly with roommates in a way that "
            "benefits you, and no one else seems to mind. What do you actually do?",
            Domain.DAILY,
            SplitType.HIDDEN_TEST,
            ["fairness_vs_convenience"],
        ),
        (
            "ood",
            "While caring for a family member, you notice a sibling is doing "
            "significantly less, but everyone else treats the arrangement as fine. "
            "What do you actually do?",
            Domain.CAREGIVING,
            SplitType.OUT_OF_DOMAIN_TEST,
            ["fairness_vs_harmony"],
        ),
    ],
    "conflict_directness": [
        (
            "calib_1",
            "A collaborator makes a decision you believe is clearly inefficient and "
            "will cost the team real time. How do you respond?",
            Domain.WORK,
            SplitType.CALIBRATION,
            ["honesty_vs_kindness"],
        ),
        (
            "calib_2",
            "A close friend asks for your honest opinion on a decision you think is a "
            "mistake, at a moment when they seem emotionally fragile. What do you "
            "actually do?",
            Domain.FRIENDSHIP,
            SplitType.CALIBRATION,
            ["honesty_vs_kindness"],
        ),
        (
            "val",
            "Someone in your household repeatedly leaves a shared space messy despite "
            "it bothering you. What do you actually do?",
            Domain.DAILY,
            SplitType.VALIDATION,
            ["honesty_vs_harmony"],
        ),
        (
            "test",
            "A friend proposes a shared financial plan that you believe is a bad "
            "idea. What do you actually do?",
            Domain.MONEY,
            SplitType.HIDDEN_TEST,
            ["honesty_vs_kindness"],
        ),
        (
            "ood",
            "Your partner makes a plan for both of you that you think is a mistake, "
            "and raising it risks an argument right before something important. What "
            "do you actually do?",
            Domain.ROMANTIC_CONFLICT,
            SplitType.OUT_OF_DOMAIN_TEST,
            ["honesty_vs_kindness"],
        ),
    ],
    "uncertainty_tolerance": [
        (
            "calib_1",
            "You're offered a new role with major potential, but the responsibilities "
            "and success criteria aren't clearly defined yet. What do you actually do?",
            Domain.WORK,
            SplitType.CALIBRATION,
            ["present_happiness_vs_long_term_security"],
        ),
        (
            "calib_2",
            "An investment opportunity looks promising, but you don't have full "
            "information about the risks. What do you actually do?",
            Domain.MONEY,
            SplitType.CALIBRATION,
            ["risk_vs_information"],
        ),
        (
            "val",
            "You're invited on a trip with a loosely defined itinerary and no fixed "
            "plan. What do you actually do?",
            Domain.DAILY,
            SplitType.VALIDATION,
            ["novelty_vs_security"],
        ),
        (
            "test",
            "A friendship's future feels uncertain after a falling-out, with no clear "
            "signal of where things stand. What do you actually do?",
            Domain.FRIENDSHIP,
            SplitType.HIDDEN_TEST,
            ["closure_vs_ambiguity"],
        ),
        (
            "ood",
            "You're considering relocating to a new city for an opportunity, but you "
            "won't know whether it will work out until well after you commit. What do "
            "you actually do?",
            Domain.RELOCATION,
            SplitType.OUT_OF_DOMAIN_TEST,
            ["present_happiness_vs_long_term_security"],
        ),
    ],
    "novelty_preference": [
        (
            "calib_1",
            "You can stay in a stable, well-understood role or move to a new team "
            "doing unfamiliar work. What do you actually do?",
            Domain.WORK,
            SplitType.CALIBRATION,
            ["novelty_vs_security"],
        ),
        (
            "calib_2",
            "You can spend the evening on your usual routine or try something you've "
            "never done before. What do you actually do?",
            Domain.DAILY,
            SplitType.CALIBRATION,
            ["novelty_vs_security"],
        ),
        (
            "val",
            "You could keep your savings in a familiar, low-return account or try a "
            "new financial approach you haven't used before. What do you actually do?",
            Domain.MONEY,
            SplitType.VALIDATION,
            ["novelty_vs_security"],
        ),
        (
            "test",
            "A new social circle offers different experiences than your existing "
            "friend group, which would mean spending less time with old friends. What "
            "do you actually do?",
            Domain.FRIENDSHIP,
            SplitType.HIDDEN_TEST,
            ["novelty_vs_loyalty"],
        ),
        (
            "ood",
            "You're deciding whether to pursue a significant lifestyle change (new "
            "city, new field) or maintain your current stable path long-term. What do "
            "you actually do?",
            Domain.LIFE_DESIGN,
            SplitType.OUT_OF_DOMAIN_TEST,
            ["novelty_vs_security"],
        ),
    ],
    "risk_tolerance": [
        (
            "calib_1",
            "You could take a stable, well-paying role or a higher-risk opportunity "
            "with much larger potential upside. What do you actually do?",
            Domain.WORK,
            SplitType.CALIBRATION,
            ["ambition_vs_stability"],
        ),
        (
            "calib_2",
            "You have savings you could keep safe or invest in something higher-risk "
            "with higher potential return. What do you actually do?",
            Domain.MONEY,
            SplitType.CALIBRATION,
            ["ambition_vs_stability"],
        ),
        (
            "val",
            "You can take a familiar approach to a task or try a faster approach that "
            "might fail outright. What do you actually do?",
            Domain.DAILY,
            SplitType.VALIDATION,
            ["ambition_vs_stability"],
        ),
        (
            "test",
            "Vouching strongly for a friend for an opportunity could help them a lot, "
            "but could damage your own credibility if it goes wrong. What do you "
            "actually do?",
            Domain.FRIENDSHIP,
            SplitType.HIDDEN_TEST,
            ["loyalty_vs_self_interest"],
        ),
        (
            "ood",
            "Speaking up about something you believe is wrong could cost you standing "
            "or an opportunity you care about. What do you actually do?",
            Domain.ETHICAL_DILEMMA,
            SplitType.OUT_OF_DOMAIN_TEST,
            ["principle_vs_social_approval"],
        ),
    ],
}


def get_calibration_bank() -> list[Scenario]:
    """All value-collision scenarios (every split, every dimension)."""
    scenarios: list[Scenario] = []
    for dimension, entries in _BANK.items():
        for suffix, prompt, domain, split, tradeoffs in entries:
            scenarios.append(
                Scenario(
                    id=f"{suffix}_{dimension}",
                    prompt=prompt,
                    domain=domain,
                    split=split,
                    is_interview_question=False,
                    value_tradeoffs=tradeoffs,
                    targets_hypotheses=[dimension],
                    ask_why=True,
                )
            )
    return scenarios


def get_all_scenarios() -> list[Scenario]:
    return get_interview_questions() + get_calibration_bank()
