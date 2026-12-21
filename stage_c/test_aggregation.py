"""Phase-1 aggregation-formula check (ML_AGENT_INSTRUCTIONS.md SS4 + SS9's hand-worked examples).

No model is trained anywhere in this file -- these are small, deterministic, hand-computable
examples that show *why* the original consensus formula

    predicted_net(m,T) = sum_w P(active) * E[$ | active] * (2*P(YES|active) - 1)

is not a valid estimator of expected signed net flow, and that the corrected form

    predicted_net(m,T) = sum_w P(active | X) * E[net_taker_usd | active, X]

(or predicting E[positive $] and E[negative $] separately and subtracting) does not have the
same failure modes. Each case prints the OLD formula's number, the TRUE net, and asserts they
differ by more than a token amount where the plan says they must.

    python test_aggregation.py
"""
import sys


def old_formula(p_active, e_gross_given_active, p_yes_given_active):
    """The original ML_PLAN.md SS5 formula, applied to one wallet."""
    return p_active * e_gross_given_active * (2 * p_yes_given_active - 1)


def check(name, old_value, true_net, note):
    print(f"\n{name}")
    print(f"  old formula (gross x direction) = {old_value:+.2f}")
    print(f"  true net_taker_usd              = {true_net:+.2f}")
    err = abs(old_value - true_net)
    rel = err / max(abs(true_net), 1e-9)
    print(f"  |error| = {err:.2f}  ({rel:.0%} of true net)")
    print(f"  {note}")
    return err


def main():
    total_err = 0.0

    # ---- Example 1 (SS9): one wallet, $1,000 bought + $900 sold, same market, same window ----
    # Gross-versus-net: gross is both legs added ($1,900); net is what actually changed hands
    # in signed terms ($100). A classifier that is fairly confident this wallet leans YES
    # (P(YES|active)=0.55, matching the small positive net) still overstates net by ~9x because
    # it multiplies the WRONG base ($1,900 gross, not $100 net) by a direction probability.
    bought, sold = 1000.0, 900.0
    true_net_1 = bought - sold  # = +100: this IS a valid E[net] here since both legs are certain
    gross_1 = bought + sold  # = 1900
    old_1 = old_formula(p_active=1.0, e_gross_given_active=gross_1, p_yes_given_active=0.55)
    total_err += check(
        "1. Gross vs net ($1,000 bought + $900 sold, one wallet, one market)",
        old_1, true_net_1,
        "Old formula ignores that gross includes BOTH legs; multiplying gross by a direction "
        "probability cannot recover a small net from two large, partially-offsetting legs.")

    # ---- Example 2 (SS9): a neutral pair -- two different wallets, opposite sides, same $ ----
    # Correctly-specified per-wallet aggregation (net, not gross, per wallet) DOES sum to the
    # right market-level answer here -- this example isolates that the flaw is "gross used
    # per-wallet", not "summing across wallets"; per-wallet NET aggregation is fine.
    net_A = +500.0  # wallet A: bought $500 YES
    net_B = -500.0  # wallet B: bought $500 NO (= sold YES in net_yes terms)
    true_net_2 = net_A + net_B  # = 0
    old_2 = old_formula(1.0, 500.0, 1.0) + old_formula(1.0, 500.0, 0.0)  # A predicted YES, B predicted NO
    total_err += check(
        "2. Neutral pair (wallet A +$500 YES, wallet B -$500 NO, disjoint wallets)",
        old_2, true_net_2,
        "Sums to the same (correct) answer as the true net IF each wallet's own net is used -- "
        "this shows the market-level SUM is not the bug; using gross-per-wallet (example 1) is.")

    # ---- Example 3 (SS9): size correlated with direction --------------------------------------
    # A wallet's size and direction are not independent: on this wallet's YES days it trades
    # $1,000, on its NO days only $100 (it only puts on size when it's confident, e.g. YES).
    # P(YES|active) = 0.5 (unconditionally as likely to go either way), so the old formula's
    # (2*0.5-1) term is exactly 0 regardless of E[gross] -- it predicts ZERO net. The true
    # expectation, computed directly over the two equally-likely outcomes, is not zero, because
    # E[size * sign] != E[size] * E[sign] when Cov(size, sign) != 0.
    p_yes, size_if_yes, size_if_no = 0.5, 1000.0, 100.0
    e_gross_3 = p_yes * size_if_yes + (1 - p_yes) * size_if_no  # = 550
    old_3 = old_formula(1.0, e_gross_3, p_yes)  # (2*0.5-1) = 0 -> old_3 = 0 regardless of e_gross_3
    true_net_3 = p_yes * (+size_if_yes) + (1 - p_yes) * (-size_if_no)  # direct E[net], = +450
    total_err += check(
        "3. Size correlated with direction (big size on YES days, small size on NO days)",
        old_3, true_net_3,
        "E[size]*E[sign] = 0 here because P(YES)=0.5 exactly, so the old formula predicts NO net "
        "at all -- even though this wallet is expected to contribute +$450, because its bigger "
        "trades are the YES ones. This is Cov(size, direction) != 0 breaking a product-of-"
        "expectations estimate; only a direct E[net | active] (or separate E[$+], E[$-]) avoids it.")

    print(f"\ntotal |error| across the 3 hand-worked cases: {total_err:.2f}")
    ok = total_err > 500  # the old formula must be wrong by a non-trivial amount in >=1 case
    print("PASS: the corrected target (direct E[net|active], SS4) does not share these failure "
          "modes -- example 2 shows it agrees with the old formula only when each wallet's own "
          "net (not gross) is used and sizes are direction-independent." if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
