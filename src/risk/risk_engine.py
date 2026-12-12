def apply_risk_rules(
    amount: float,
    transaction_type: str,
    ml_probability: float,
    existing_rule_flag: int = 0,
):
    """
    Combines ML prediction with business/rule-based signals.

    ML probability remains the ML model's probability.
    Business rules can increase the final risk level,
    but they do not change the ML probability.
    """

    # Start from ML result
    if ml_probability >= 0.95:
        risk_level = "HIGH"
        decision = "BLOCK"
    elif ml_probability >= 0.30:
        risk_level = "MEDIUM"
        decision = "REVIEW"
    else:
        risk_level = "LOW"
        decision = "APPROVE"

    triggered_rules = []

    # Existing fraud-rule system
    if int(existing_rule_flag) == 1:
        triggered_rules.append("Existing fraud rule flagged this transaction")

        # Never automatically approve a transaction
        # already flagged by the existing rule.
        if risk_level == "LOW":
            risk_level = "MEDIUM"
            decision = "REVIEW"

    # High-value transaction rule
    if amount >= 500_000:
        triggered_rules.append("High-value transaction (>= ₹5,00,000)")

        if risk_level == "LOW":
            risk_level = "MEDIUM"
            decision = "REVIEW"

    # Strong ML signal always wins
    if ml_probability >= 0.95:
        risk_level = "HIGH"
        decision = "BLOCK"

    return {
        "risk_level": risk_level,
        "decision": decision,
        "triggered_rules": triggered_rules,
    }