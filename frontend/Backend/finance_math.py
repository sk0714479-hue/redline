from typing import Any, Dict, Optional


def safe_div(
    num: Optional[float], den: Optional[float]
) -> Optional[float]:
  if num is None or den is None or den == 0:
    return None
  return num / den


def r2(val: Optional[float], digits: int = 2) -> Optional[float]:
  return round(val, digits) if val is not None else None


def compute_all_finance_math(raw: Dict[str, Any]) -> Dict[str, Any]:
  """
    Deterministically computes institutional finance, tax, and governance math
    from raw extracted figures. All monetary inputs share the same unit (e.g., INR Cr).
    """
  c = raw.get("current", {}) or {}
  p = raw.get("prior", {}) or {}

  rev = c.get("revenue")
  rev_p = p.get("revenue")
  cogs = c.get("cogs")
  gross_profit = (
      (rev - cogs)
      if (rev is not None and cogs is not None)
      else c.get("gross_profit")
  )
  gross_profit_p = (
      (rev_p - p.get("cogs"))
      if (rev_p is not None and p.get("cogs") is not None)
      else p.get("gross_profit")
  )

  pbt = c.get("pbt")
  ebit = c.get("ebit")
  ebitda = c.get("ebitda")
  pat = c.get("net_profit")
  pat_p = p.get("net_profit")
  ocf = c.get("operating_cash_flow")
  capex = c.get("capex")
  interest = c.get("interest_expense")

  # Tax inputs
  tax_expense = c.get("tax_expense")
  cash_tax_paid = c.get("cash_tax_paid")
  deferred_tax_asset = c.get("deferred_tax_asset")
  deferred_tax_liab = c.get("deferred_tax_liab")
  disputed_tax = c.get("disputed_tax")
  statutory_tax_rate = 0.2517  # India New Corporate Tax Regime (22% + 10% surcharge + 4% cess)

  # Governance & Executive Pay inputs
  audit_fee = c.get("audit_fee")
  non_audit_fee = c.get("non_audit_fee")
  ceo_remuneration = c.get("ceo_remuneration")
  promoter_pledge_pct = c.get("promoter_pledge_pct")
  promoter_pledge_pct_p = p.get("promoter_pledge_pct")

  # Debt maturity wall
  debt_lt_1y = c.get("debt_due_lt_1y")
  debt_1_3y = c.get("debt_due_1_3y")
  debt_gt_3y = c.get("debt_due_gt_3y")

  tax_rate_for_wacc = c.get("effective_tax_rate")
  if tax_rate_for_wacc is None and tax_expense is not None and pbt and pbt > 0:
    tax_rate_for_wacc = tax_expense / pbt
  if tax_rate_for_wacc is None:
    tax_rate_for_wacc = statutory_tax_rate

  assets = c.get("total_assets")
  assets_p = p.get("total_assets")
  ca = c.get("current_assets")
  ca_p = p.get("current_assets")
  cl = c.get("current_liabilities")
  cl_p = p.get("current_liabilities")
  cash = c.get("cash")
  receivables = c.get("receivables")
  receivables_p = p.get("receivables")
  inventory = c.get("inventory")
  payables = c.get("payables")
  ppe = c.get("ppe")
  ppe_p = p.get("ppe")
  depr = c.get("depreciation")
  depr_p = p.get("depreciation")
  sga = c.get("sga")
  sga_p = p.get("sga")

  equity = c.get("total_equity")
  retained = c.get("retained_earnings") or equity
  total_debt = c.get("total_debt")
  total_debt_p = p.get("total_debt")
  lt_debt = c.get("long_term_debt")
  lt_debt = total_debt if lt_debt is None else lt_debt
  lt_debt_p = p.get("long_term_debt")
  lt_debt_p = total_debt_p if lt_debt_p is None else lt_debt_p
  total_liab = (
      c.get("total_liabilities")
      if c.get("total_liabilities") is not None
      else (
          (assets - equity)
          if (assets is not None and equity is not None)
          else None
      )
  )

  mkt_cap = c.get("market_cap")
  contingent = c.get("contingent_liabilities")
  rpt = c.get("related_party_txns")

  # 1. Free Cash Flow & Growth
  fcf = (ocf - abs(capex)) if None not in (ocf, capex) else None
  rev_growth = (
      safe_div(rev - rev_p, rev_p) if (rev is not None and rev_p) else None
  )
  pat_growth = (
      safe_div(pat - pat_p, abs(pat_p))
      if (pat is not None and pat_p)
      else None
  )

  # 2. DuPont 3-Step Analysis
  net_margin = safe_div(pat, rev)
  asset_turnover = safe_div(rev, assets)
  eq_multiplier = safe_div(assets, equity)
  roe = (
      (net_margin * asset_turnover * eq_multiplier)
      if None not in (net_margin, asset_turnover, eq_multiplier)
      else safe_div(pat, equity)
  )
  capital_employed = (
      (assets - cl)
      if (assets is not None and cl is not None)
      else ((equity + total_debt) if None not in (equity, total_debt) else None)
  )
  roce = safe_div(ebit, capital_employed)

  # 3. Working Capital Cycle
  dso = (safe_div(receivables, rev) * 365) if (receivables is not None and rev) else None
  dio = (safe_div(inventory, cogs) * 365) if (inventory is not None and cogs) else None
  dpo = (safe_div(payables, cogs) * 365) if (payables is not None and cogs) else None
  ccc = (
      (dso + dio - dpo)
      if (dso is not None and dio is not None and dpo is not None)
      else None
  )

  # 4. Solvency, Liquidity & Earnings Quality
  current_ratio = safe_div(ca, cl)
  quick_ratio = (
      safe_div(ca - (inventory or 0), cl) if (ca is not None and cl) else None
  )
  debt_to_equity = safe_div(total_debt, equity)
  debt_to_ebitda = safe_div(total_debt, ebitda)
  interest_coverage = safe_div(ebit, interest)
  ocf_to_pat = safe_div(ocf, pat)
  cash_trap = bool(ocf is not None and pat is not None and pat > 0 and ocf < pat * 0.7)

  # 5. Tax Forensics
  etr = safe_div(tax_expense, pbt) if (tax_expense is not None and pbt and pbt > 0) else None
  etr_gap_bps = (
      round((etr - statutory_tax_rate) * 10000)
      if etr is not None
      else None
  )
  cash_tax_vs_expense_pct = (
      safe_div(cash_tax_paid, tax_expense)
      if (cash_tax_paid is not None and tax_expense and tax_expense > 0)
      else None
  )
  disputed_tax_pct_nw = safe_div(disputed_tax, equity)
  disputed_tax_pct_pat = (
      safe_div(disputed_tax, pat) if (disputed_tax is not None and pat and pat > 0) else None
  )

  # 6. Altman Z-Score
  z_score = None
  z_zone = "Insufficient data"
  if None not in (assets, ca, cl, retained, ebit, total_liab, rev) and assets > 0:
    eq_val = mkt_cap if mkt_cap is not None else equity
    if eq_val is not None and total_liab > 0:
      z_score = (
          1.2 * ((ca - cl) / assets)
          + 1.4 * (retained / assets)
          + 3.3 * (ebit / assets)
          + 0.6 * (eq_val / total_liab)
          + 1.0 * (rev / assets)
      )
      z_zone = (
          "Safe Zone"
          if z_score > 2.99
          else ("Grey Zone (Caution)" if z_score >= 1.81 else "Distress Zone")
      )

  # 7. Beneish M-Score
  m_score = None
  m_zone = "Insufficient multi-year data"
  if None not in (
      receivables, rev, receivables_p, rev_p, gross_profit, gross_profit_p,
      assets, assets_p, ppe, ppe_p, depr, depr_p, sga, sga_p, total_debt,
      total_debt_p, pat, ocf,
  ):
    try:
      dsri = (receivables / rev) / (receivables_p / rev_p)
      gmi = (gross_profit_p / rev_p) / (gross_profit / rev)
      aqi = (
          (1 - (ca + ppe) / assets) / (1 - (ca_p + ppe_p) / assets_p)
          if (ca and ca_p)
          else 1.0
      )
      sgi = rev / rev_p
      depi = (depr_p / (ppe_p + depr_p)) / (depr / (ppe + depr))
      sgai = (sga / rev) / (sga_p / rev_p)
      lvgi = (
          ((total_debt + cl) / assets) / ((total_debt_p + cl_p) / assets_p)
          if (cl and cl_p)
          else 1.0
      )
      tata = (pat - ocf) / assets
      m_score = (
          -4.84
          + 0.92 * dsri
          + 0.528 * gmi
          + 0.404 * aqi
          + 0.892 * sgi
          + 0.115 * depi
          - 0.172 * sgai
          + 4.679 * tata
          - 0.327 * lvgi
      )
      m_zone = (
          "Elevated Risk (> -1.78)"
          if m_score > -1.78
          else "Unlikely Manipulator (≤ -1.78)"
      )
    except (ZeroDivisionError, TypeError):
      m_score = None

  # 8. Piotroski F-Score
  f_score = 0
  f_checks = []
  for label, cond in [
      ("Positive Net Income", pat > 0 if pat is not None else None),
      ("Positive OCF", ocf > 0 if ocf is not None else None),
      ("OCF > Net Income", ocf > pat if None not in (ocf, pat) else None),
      (
          "ROA Improved",
          (pat / assets) > (pat_p / assets_p)
          if None not in (pat, pat_p, assets, assets_p) and assets and assets_p
          else None,
      ),
      (
          "Lower LT Debt/Assets",
          (lt_debt / assets) <= (lt_debt_p / assets_p)
          if None not in (lt_debt, lt_debt_p) and assets and assets_p
          else None,
      ),
      (
          "Higher Current Ratio",
          (ca / cl) > (ca_p / cl_p)
          if None not in (ca, cl, ca_p, cl_p) and cl and cl_p
          else None,
      ),
      (
          "Gross Margin Expanded",
          (gross_profit / rev) > (gross_profit_p / rev_p)
          if None not in (gross_profit, gross_profit_p, rev, rev_p) and rev and rev_p
          else None,
      ),
      (
          "Asset Turnover Improved",
          (rev / assets) > (rev_p / assets_p)
          if None not in (rev, rev_p, assets, assets_p) and assets and assets_p
          else None,
      ),
      (
          "No New Shares Issued",
          c.get("shares_outstanding") <= p.get("shares_outstanding")
          if None not in (c.get("shares_outstanding"), p.get("shares_outstanding"))
          else None,
      ),
  ]:
    if cond is not None:
      f_score += int(cond)
      f_checks.append({"check": label, "passed": cond})

  # 9. Valuation & WACC
  ev = (mkt_cap + total_debt - cash) if None not in (mkt_cap, total_debt, cash) else None
  ev_ebitda = safe_div(ev, ebitda) if (ev is not None and ebitda) else None
  fcf_yield = safe_div(fcf, mkt_cap) if (fcf is not None and mkt_cap) else None
  kd = safe_div(interest, total_debt) if (interest and total_debt) else 0.09
  ke = 0.07 + 1.0 * 0.055
  equity_value = mkt_cap if mkt_cap is not None else equity
  total_cap = (equity_value + total_debt) if None not in (equity_value, total_debt) else 0
  wacc = (
      (equity_value / total_cap) * ke
      + (total_debt / total_cap) * kd * (1 - tax_rate_for_wacc)
      if total_cap > 0
      else None
  )

  # 10. Governance & Executive Pay Checks
  contingent_pct_nw = safe_div(contingent, equity)
  rpt_pct_rev = safe_div(rpt, rev)
  audit_fee_pct_rev = safe_div(audit_fee, rev)
  non_audit_ratio = safe_div(non_audit_fee, audit_fee)
  ceo_pay_pct_pat = (
      safe_div(ceo_remuneration, pat)
      if (ceo_remuneration is not None and pat and pat > 0)
      else None
  )
  pledge_delta = (
      round(promoter_pledge_pct - promoter_pledge_pct_p, 2)
      if (promoter_pledge_pct is not None and promoter_pledge_pct_p is not None)
      else None
  )

  return {
      "forensic": {
          "altman_z": r2(z_score),
          "altman_zone": z_zone,
          "beneish_m": r2(m_score),
          "beneish_zone": m_zone,
          "piotroski_f": f_score,
          "piotroski_max": len(f_checks),
          "piotroski_details": f_checks,
          "cash_conversion_trap": cash_trap,
      },
      "tax": {
          "tax_expense": r2(tax_expense),
          "cash_tax_paid": r2(cash_tax_paid),
          "effective_tax_rate_pct": r2(etr * 100 if etr is not None else None),
          "statutory_tax_rate_pct": round(statutory_tax_rate * 100, 2),
          "etr_gap_bps": etr_gap_bps,
          "cash_tax_vs_expense_pct": r2(
              cash_tax_vs_expense_pct * 100
              if cash_tax_vs_expense_pct is not None
              else None
          ),
          "deferred_tax_asset": r2(deferred_tax_asset),
          "deferred_tax_liab": r2(deferred_tax_liab),
          "disputed_tax": r2(disputed_tax),
          "disputed_tax_pct_nw": r2(
              disputed_tax_pct_nw * 100
              if disputed_tax_pct_nw is not None
              else None
          ),
          "disputed_tax_pct_pat": r2(
              disputed_tax_pct_pat * 100
              if disputed_tax_pct_pat is not None
              else None
          ),
      },
      "dupont": {
          "net_margin_pct": r2(net_margin * 100 if net_margin is not None else None),
          "asset_turnover": r2(asset_turnover),
          "equity_multiplier": r2(eq_multiplier),
          "roe_pct": r2(roe * 100 if roe is not None else None),
          "roce_pct": r2(roce * 100 if roce is not None else None),
      },
      "efficiency": {
          "dso_days": r2(dso, 1),
          "dio_days": r2(dio, 1),
          "dpo_days": r2(dpo, 1),
          "ccc_days": r2(ccc, 1),
      },
      "solvency": {
          "current_ratio": r2(current_ratio),
          "quick_ratio": r2(quick_ratio),
          "debt_to_equity": r2(debt_to_equity),
          "debt_to_ebitda": r2(debt_to_ebitda),
          "interest_coverage": r2(interest_coverage),
          "ocf_to_pat_pct": r2(ocf_to_pat * 100 if ocf_to_pat is not None else None),
      },
      "valuation": {
          "fcf": r2(fcf),
          "rev_growth_pct": r2(rev_growth * 100 if rev_growth is not None else None),
          "pat_growth_pct": r2(pat_growth * 100 if pat_growth is not None else None),
          "wacc_pct": r2(wacc * 100 if wacc is not None else None),
          "ev_ebitda": r2(ev_ebitda),
          "fcf_yield_pct": r2(fcf_yield * 100 if fcf_yield is not None else None),
      },
      "governance": {
          "contingent_pct_nw": r2(
              contingent_pct_nw * 100 if contingent_pct_nw is not None else None
          ),
          "rpt_pct_rev": r2(rpt_pct_rev * 100 if rpt_pct_rev is not None else None),
          "audit_fee": r2(audit_fee),
          "non_audit_fee": r2(non_audit_fee),
          "audit_fee_pct_rev": r2(
              audit_fee_pct_rev * 100 if audit_fee_pct_rev is not None else None
          ),
          "non_audit_to_audit_ratio": r2(non_audit_ratio),
          "ceo_remuneration": r2(ceo_remuneration),
          "ceo_pay_pct_pat": r2(
              ceo_pay_pct_pat * 100 if ceo_pay_pct_pat is not None else None
          ),
          "promoter_pledge_pct": r2(promoter_pledge_pct),
          "pledge_delta_pct": pledge_delta,
      },
      "cash_bridge": {
          "ebitda": r2(ebitda),
          "ocf": r2(ocf),
          "capex": r2(-abs(capex) if capex is not None else None),
          "fcf": r2(fcf),
      },
      "debt_wall": {
          "lt_1y": r2(debt_lt_1y),
          "y1_3": r2(debt_1_3y),
          "gt_3y": r2(debt_gt_3y),
      },
  }
