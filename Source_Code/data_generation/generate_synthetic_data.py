"""
Synthetic financial-document generator for Theme 12: AI Financial Document Q&A Assistant.

Creates 4 FICTITIOUS companies with internally consistent financials (balance sheet balances,
cash flow reconciles to cash, ratios derive from the statements) and writes:

  Dataset/Synthetic_Documents/annual_reports/*.pdf     full annual reports (FY2024 vs FY2023)
  Dataset/Synthetic_Documents/balance_sheets/*.pdf     stand-alone balance sheets
  Dataset/financial_statements.csv                     long-form structured data
  Dataset/Ground_Truth/kpis.json                       expected KPI values (for evaluating KPI agent)
  Dataset/Ground_Truth/qa_testset.json / .csv          questions + expected answers (for evaluating RAG)

Run:  python generate_synthetic_data.py          (needs: pip install reportlab)
All amounts are USD millions unless stated. Output is deterministic (no randomness).
"""
import csv
import json
import os
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (BaseDocTemplate, Frame, PageBreak, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "Dataset"))
AR_DIR = os.path.join(ROOT, "Synthetic_Documents", "annual_reports")
BS_DIR = os.path.join(ROOT, "Synthetic_Documents", "balance_sheets")
QR_DIR = os.path.join(ROOT, "Synthetic_Documents", "quarterly_results")
CALL_DIR = os.path.join(ROOT, "Synthetic_Documents", "earnings_calls")
GT_DIR = os.path.join(ROOT, "Ground_Truth")
for d in (AR_DIR, BS_DIR, QR_DIR, CALL_DIR, GT_DIR):
    os.makedirs(d, exist_ok=True)

r1 = lambda x: round(x + 0.0, 1)

# --------------------------------------------------------------------------------------
# Company definitions
# --------------------------------------------------------------------------------------
COMPANIES = [
    dict(
        key="aurora", name="Aurora Retail Holdings Inc.", short="Aurora", sector="Consumer Retail",
        hq="Columbus, Ohio, USA", employees=(31200, 33400), shares=120.0, ceo="Marissa Conrad",
        cfo="Daniel Whitfield", chair="Helen Okafor", auditor="Fairbridge and Partners LLP",
        rev0=4200.0,
        base=dict(cash=310.0, ar=95.0, inv=620.0, oca=80.0, ppe=1150.0, intang=240.0,
                  ap=540.0, accr=210.0, std=120.0, ltd=700.0, share_cap=400.0),
        years={
            2023: dict(g=.06, gm=.340, rd=0.0, sga=.235, da=.035, rate=.055, tax=.24, dso=8, dio=75,
                       dpo=55, oca=.019, accr=.050, capex=.045, payout=.30, dlt=0.0, dstd=0.0),
            2024: dict(g=.08, gm=.355, rd=0.0, sga=.232, da=.035, rate=.055, tax=.24, dso=8, dio=72,
                       dpo=56, oca=.019, accr=.051, capex=.050, payout=.32, dlt=-60.0, dstd=0.0),
        },
        segments=[("Stores", [.68, .62]), ("E-commerce", [.22, .27]), ("Private Label and Other", [.10, .11])],
        about=("Aurora Retail Holdings Inc. is a mid-sized omnichannel retailer of home goods, apparel and "
               "everyday essentials, operating physical stores across the American Midwest and a growing "
               "online marketplace. The Company serves roughly 14 million loyalty members."),
        strategy=["Grow e-commerce through same-day delivery from existing stores.",
                  "Expand the higher-margin private-label range to 30% of store sales by FY2026.",
                  "Reduce inventory days through improved demand forecasting.",
                  "Repay long-term debt from free cash flow while sustaining dividends."],
        risks=[("Consumer demand", "Discretionary spending is sensitive to inflation and employment levels."),
               ("Supply chain", "Reliance on overseas suppliers exposes Aurora to freight cost and port delays."),
               ("Competition", "Large online platforms continue to pressure pricing and customer acquisition cost."),
               ("Inventory", "Fashion-led categories carry markdown risk if forecasts prove inaccurate."),
               ("Cyber security", "A breach of customer or payment data could damage trust and cause penalties.")],
        ops=[("Number of stores", 412, 428, ""), ("Loyalty members (millions)", 12.6, 14.1, ""),
             ("Same-store sales growth (%)", 3.1, 4.6, ""), ("Online orders (millions)", 21.4, 29.8, "")],
        outlook="Management expects FY2025 revenue growth of 6% to 8% and capital expenditure of about 5% of revenue.",
        debt_split=[("Senior unsecured notes due 2028", .6), ("Term loan due 2027", .4)],
        drivers=("growth in e-commerce and a better private-label mix, partly offset by higher fulfilment costs",
                 "lower promotional activity and improved sourcing costs"),
    ),
    dict(
        key="helix", name="Helix Pharma Industries Ltd.", short="Helix", sector="Pharmaceuticals",
        hq="Cambridge, Massachusetts, USA", employees=(9800, 10400), shares=80.0, ceo="Dr. Anita Rao",
        cfo="Peter Lindqvist", chair="Robert Hallworth", auditor="Fairbridge and Partners LLP",
        rev0=2800.0,
        base=dict(cash=900.0, ar=560.0, inv=380.0, oca=120.0, ppe=1300.0, intang=900.0,
                  ap=210.0, accr=330.0, std=80.0, ltd=600.0, share_cap=700.0),
        years={
            2023: dict(g=.09, gm=.720, rd=.160, sga=.280, da=.050, rate=.050, tax=.19, dso=75, dio=150,
                       dpo=80, oca=.043, accr=.118, capex=.060, payout=.25, dlt=0.0, dstd=0.0),
            2024: dict(g=.11, gm=.730, rd=.165, sga=.272, da=.050, rate=.050, tax=.19, dso=74, dio=145,
                       dpo=80, oca=.043, accr=.120, capex=.065, payout=.25, dlt=100.0, dstd=0.0),
        },
        segments=[("Oncology", [.38, .41]), ("Cardiovascular", [.29, .27]),
                  ("Immunology", [.21, .22]), ("Generics and Other", [.12, .10])],
        about=("Helix Pharma Industries Ltd. discovers, develops and markets prescription medicines in oncology, "
               "cardiovascular disease and immunology, selling in 62 countries through hospitals, pharmacies and "
               "distributors."),
        strategy=["Advance the late-stage oncology pipeline, including two Phase III programmes.",
                  "Invest in a new biologics manufacturing site financed partly by new long-term debt.",
                  "Expand access in emerging markets through local partnerships.",
                  "Maintain R&D spend at 16% to 17% of revenue."],
        risks=[("Patent expiry", "Loss of exclusivity on key products can sharply reduce revenue."),
               ("Clinical trial outcomes", "Late-stage trials may fail or require additional studies."),
               ("Regulation and pricing", "Government price controls and approval delays affect profitability."),
               ("Manufacturing quality", "Quality lapses may trigger recalls or supply interruptions."),
               ("Currency", "Around 55% of revenue is earned outside the United States.")],
        ops=[("Products on market", 38, 41, ""), ("Clinical programmes in Phase III", 4, 5, ""),
             ("Countries served", 58, 62, ""), ("R&D headcount", 2650, 2810, "")],
        outlook="Helix expects FY2025 revenue growth of 9% to 11% with R&D spend held near 16.5% of revenue.",
        debt_split=[("Senior notes due 2030", .55), ("Green bond due 2032 (biologics site)", .45)],
        drivers=("strong uptake of newly launched oncology treatments and volume growth in emerging markets",
                 "favourable product mix and manufacturing efficiencies"),
    ),
    dict(
        key="meridian", name="Meridian Cloud Software Corp.", short="Meridian", sector="Software and Cloud Services",
        hq="Austin, Texas, USA", employees=(4300, 5100), shares=150.0, ceo="Kevin Tanaka",
        cfo="Sofia Marchetti", chair="Linda Prescott", auditor="Brightwater Audit Group",
        rev0=1500.0,
        base=dict(cash=1100.0, ar=330.0, inv=0.0, oca=90.0, ppe=260.0, intang=410.0,
                  ap=40.0, accr=270.0, std=0.0, ltd=400.0, share_cap=900.0),
        years={
            2023: dict(g=.22, gm=.780, rd=.220, sga=.380, da=.040, rate=.045, tax=.21, dso=70, dio=0,
                       dpo=40, oca=.05, accr=.185, capex=.040, payout=0.0, dlt=0.0, dstd=0.0),
            2024: dict(g=.25, gm=.790, rd=.215, sga=.360, da=.040, rate=.045, tax=.21, dso=68, dio=0,
                       dpo=40, oca=.05, accr=.190, capex=.040, payout=0.0, dlt=0.0, dstd=0.0),
        },
        segments=[("Subscription", [.74, .77]), ("Usage-based Cloud Services", [.17, .16]),
                  ("Professional Services", [.09, .07])],
        about=("Meridian Cloud Software Corp. provides a subscription analytics and workflow-automation platform to "
               "mid-market and enterprise customers. Revenue is mostly recurring, and the Company has more than "
               "9,000 customers."),
        strategy=["Embed AI assistants across the platform to lift average revenue per customer.",
                  "Increase net revenue retention above 118%.",
                  "Open two additional cloud regions in Europe and Asia-Pacific.",
                  "Deliver operating margin expansion of at least 2 percentage points a year."],
        risks=[("Customer concentration", "The ten largest customers account for 19% of revenue."),
               ("Technology change", "Rapid advances in AI may erode the differentiation of the platform."),
               ("Security and uptime", "Outages or breaches would harm renewals and reputation."),
               ("Talent", "Competition for engineers raises compensation expense and attrition risk."),
               ("Cloud costs", "Hosting costs depend on a small number of infrastructure providers.")],
        ops=[("Customers", 7600, 9100, ""), ("Net revenue retention (%)", 114, 117, ""),
             ("Annual recurring revenue (USD millions)", 1330.0, 1690.0, ""), ("Customer churn (%)", 7.2, 6.1, "")],
        outlook="Meridian expects FY2025 revenue growth of 21% to 24% and continued margin expansion.",
        debt_split=[("Convertible notes due 2029", 1.0)],
        drivers=("new customer wins, rising subscription renewals and adoption of the AI assistant add-on",
                 "scale benefits in hosting and customer support"),
    ),
    dict(
        key="granite", name="Granite Manufacturing Co.", short="Granite", sector="Industrial Manufacturing",
        hq="Pittsburgh, Pennsylvania, USA", employees=(14800, 14100), shares=200.0, ceo="Thomas Eriksen",
        cfo="Grace Nwosu", chair="Walter Blackwood", auditor="Brightwater Audit Group",
        rev0=3300.0, rev_2021=3150.0, emp22=15200,
        base=dict(cash=150.0, ar=480.0, inv=640.0, oca=60.0, ppe=1900.0, intang=150.0,
                  ap=410.0, accr=190.0, std=250.0, ltd=1150.0, share_cap=500.0),
        years={
            2022: dict(g=3300.0 / 3150.0 - 1, gm=.245, rd=.015, sga=.115, da=.055, rate=.068, tax=.23, dso=0, dio=0,
                       dpo=0, oca=0, accr=0, capex=0, payout=.25, dlt=0.0, dstd=0.0),
            2023: dict(g=-.015, gm=.185, rd=.015, sga=.125, da=.056, rate=.070, tax=.23, dso=53, dio=72,
                       dpo=48, oca=.018, accr=.058, capex=.040, payout=0.0, dlt=50.0, dstd=0.0),
            2024: dict(g=.045, gm=.232, rd=.015, sga=.118, da=.054, rate=.070, tax=.23, dso=51, dio=66,
                       dpo=50, oca=.018, accr=.060, capex=.032, payout=.20, dlt=-120.0, dstd=-40.0),
        },
        segments=[("Industrial Components", [.46, .45]), ("Heavy Equipment", [.34, .36]),
                  ("Aftermarket Services", [.20, .19])],
        about=("Granite Manufacturing Co. makes precision industrial components, heavy equipment and aftermarket "
               "services for the construction, mining and energy sectors from 17 plants in North America and Europe."),
        strategy=["Restore profitability through plant consolidation and procurement savings.",
                  "Reduce net debt by repaying long-term borrowings from operating cash flow.",
                  "Grow aftermarket services as a steadier, higher-margin revenue stream.",
                  "Resume dividends once leverage targets are met."],
        risks=[("Cyclical demand", "Construction and mining capital spending is highly cyclical."),
               ("Commodity prices", "Steel and energy costs materially affect gross margin."),
               ("Leverage", "Elevated debt limits flexibility if earnings weaken again."),
               ("Restructuring execution", "Plant consolidation may cause disruption or cost overruns."),
               ("Labour relations", "Several plants operate under collective agreements expiring in FY2026.")],
        ops=[("Manufacturing plants", 19, 17, ""), ("Order backlog (USD millions)", 1480.0, 1710.0, ""),
             ("On-time delivery (%)", 88.5, 93.2, ""), ("Safety incident rate (per 200,000 hours)", 1.9, 1.3, "")],
        outlook="Granite expects FY2025 revenue growth of 3% to 5% and further gross margin improvement.",
        debt_split=[("Senior secured term loan due 2027", .7), ("Revolving credit facility due 2026", .3)],
        drivers=("recovery in heavy equipment orders and price increases passed on to customers",
                 "lower steel costs, plant consolidation savings and improved production efficiency"),
        ops22=[20, 1520.0, 87.0, 2.2],
        seg22={"Industrial Components": .47, "Heavy Equipment": .33, "Aftermarket Services": .20},
        headline_by={2023: "Fiscal 2023 was a difficult year for Granite.",
                     2024: "Fiscal 2024 was the year Granite returned to profit."},
        strategy_by={2023: ["Cut costs by consolidating the manufacturing network, starting with the closure of the Dayton, Ohio and Sheffield, United Kingdom plants.",
                            "Protect liquidity: suspend the dividend and defer non-essential capital expenditure.",
                            "Renegotiate steel supply contracts and add price-adjustment clauses to new orders.",
                            "Grow aftermarket services as a steadier revenue stream."]},
        drivers_by={2023: ("softer heavy equipment orders as customers deferred capital projects",
                           "higher steel and energy costs that could not be fully passed on, and one-off plant consolidation costs of USD 27 million included in cost of goods sold")},
        outlook_by={2023: "Granite expects FY2024 revenue growth of 2% to 5% and a gross margin recovery to above 21%. Capital expenditure is expected to be about 3% of revenue."},
        events_by={2023: "On 8 February 2024 the Board approved the closure of two plants, Dayton (Ohio, USA) and Sheffield (United Kingdom), with production transferred to existing sites. The closures are expected to deliver annualised savings of USD 38 million.",
                   2024: "On 11 February 2025 the Board approved the prepayment of USD 100 million of the senior secured term loan during FY2025."},
        q_commentary={
            2023: ["Demand for heavy equipment was softer as customers deferred capital projects, and steel costs remained elevated. Aftermarket services were stable.",
                   "Margins declined further as higher energy costs and under-absorbed fixed costs weighed on production. The Board suspended the dividend to protect liquidity and began a review of the manufacturing footprint.",
                   "Gross profit was affected by one-off consolidation and inventory costs. Management announced cost-reduction measures and deferred non-essential capital expenditure.",
                   "Margins reached their low point for the year. On 8 February 2024 the Board approved the closure of the Dayton, Ohio and Sheffield, United Kingdom plants."],
            2024: ["Revenue growth returned as heavy equipment orders recovered and price increases took effect. Gross margin improved as steel costs eased.",
                   "Margin improvement continued. Receivables collection improved, supporting cash flow, and part of the revolving credit facility was repaid.",
                   "The Dayton, Ohio plant closure was completed. The Board reinstated the dividend following the improvement in earnings.",
                   "The Sheffield, United Kingdom plant closure was completed. Gross margin reached its highest level of the year and the order backlog increased to USD 1,710.0 million."]},
        q_outlook={
            2023: ["Granite continues to expect weak demand in the first half.", "Management is reviewing the manufacturing footprint.",
                   "Cost-reduction measures are expected to benefit FY2024.", "Granite expects FY2024 revenue growth of 2% to 5% and a gross margin recovery to above 21%."],
            2024: ["Granite expects gradual improvement through the year.", "Management is on track to complete two plant closures in FY2024.",
                   "Management expects a stronger fourth quarter as savings build.", "Granite expects FY2025 revenue growth of 3% to 5% and further gross margin improvement."]},
    ),
]


# Single-company project: only the company named here is generated (change to aurora / helix / meridian to switch).
ACTIVE_COMPANY = "granite"
COMPANIES = [c for c in COMPANIES if c["key"] == ACTIVE_COMPANY]

# --------------------------------------------------------------------------------------
# Financial model
# --------------------------------------------------------------------------------------
def with_totals(s):
    s = dict(s)
    s["tca"] = r1(s["cash"] + s["ar"] + s["inv"] + s["oca"])
    s["tnca"] = r1(s["ppe"] + s["intang"])
    s["ta"] = r1(s["tca"] + s["tnca"])
    s["tcl"] = r1(s["ap"] + s["accr"] + s["std"])
    s["tl"] = r1(s["tcl"] + s["ltd"])
    s["te"] = r1(s["share_cap"] + s["re"])
    s["tle"] = r1(s["tl"] + s["te"])
    assert abs(s["ta"] - s["tle"]) < 0.05, (s["ta"], s["tle"])
    return s


def opening_state(c):
    b = dict(c["base"])
    assets = b["cash"] + b["ar"] + b["inv"] + b["oca"] + b["ppe"] + b["intang"]
    b["re"] = r1(assets - (b["ap"] + b["accr"] + b["std"] + b["ltd"] + b["share_cap"]))
    return with_totals(b)


def income(prev, prev_rev, p):
    """Income statement for a year, given the prior year-end balance sheet and prior-year revenue."""
    f = {}
    f["revenue"] = r1(prev_rev * (1 + p["g"]))
    f["cogs"] = r1(f["revenue"] * (1 - p["gm"]))
    f["gross_profit"] = r1(f["revenue"] - f["cogs"])
    f["rd"] = r1(f["revenue"] * p["rd"])
    f["sga"] = r1(f["revenue"] * p["sga"])
    f["da"] = r1(f["revenue"] * p["da"])
    f["ebitda"] = r1(f["gross_profit"] - f["rd"] - f["sga"])
    f["ebit"] = r1(f["ebitda"] - f["da"])
    prev_debt = prev["std"] + prev["ltd"]
    avg_debt = prev_debt + (p["dlt"] + p["dstd"]) / 2
    f["interest_exp"] = r1(avg_debt * p["rate"])
    f["interest_inc"] = r1(prev["cash"] * 0.015)
    f["pbt"] = r1(f["ebit"] - f["interest_exp"] + f["interest_inc"])
    f["tax"] = r1(f["pbt"] * p["tax"])
    f["net_income"] = r1(f["pbt"] - f["tax"])
    f["dividends"] = r1(max(0.0, f["net_income"]) * p["payout"])
    return f


def step(c, prev, prev_rev, p):
    f = income(prev, prev_rev, p)
    s = {}
    s["ar"] = r1(f["revenue"] * p["dso"] / 365)
    s["inv"] = r1(f["cogs"] * p["dio"] / 365)
    s["oca"] = r1(f["revenue"] * p["oca"])
    s["ap"] = r1(f["cogs"] * p["dpo"] / 365)
    s["accr"] = r1(f["revenue"] * p["accr"])
    f["capex"] = r1(f["revenue"] * p["capex"])
    s["ppe"] = r1(prev["ppe"] + f["capex"] - f["da"])
    s["intang"] = prev["intang"]
    s["std"] = r1(prev["std"] + p["dstd"])
    s["ltd"] = r1(prev["ltd"] + p["dlt"])
    s["share_cap"] = prev["share_cap"]
    s["re"] = r1(prev["re"] + f["net_income"] - f["dividends"])
    f["d_ar"] = r1(s["ar"] - prev["ar"])
    f["d_inv"] = r1(s["inv"] - prev["inv"])
    f["d_oca"] = r1(s["oca"] - prev["oca"])
    f["d_ap"] = r1(s["ap"] - prev["ap"])
    f["d_accr"] = r1(s["accr"] - prev["accr"])
    f["cfo"] = r1(f["net_income"] + f["da"] - f["d_ar"] - f["d_inv"] - f["d_oca"] + f["d_ap"] + f["d_accr"])
    f["cfi"] = r1(-f["capex"])
    f["net_borrow"] = r1(p["dlt"] + p["dstd"])
    f["cff"] = r1(f["net_borrow"] - f["dividends"])
    f["net_cash_change"] = r1(f["cfo"] + f["cfi"] + f["cff"])
    s["cash"] = r1(prev["cash"] + f["net_cash_change"])
    return f, with_totals(s)


def ratios_for(c, f, s, prev_rev):
    debt = s["std"] + s["ltd"]
    return {
        "revenue_growth_pct": round((f["revenue"] / prev_rev - 1) * 100, 1) if prev_rev else None,
        "gross_margin_pct": round(f["gross_profit"] / f["revenue"] * 100, 1),
        "ebitda_margin_pct": round(f["ebitda"] / f["revenue"] * 100, 1),
        "operating_margin_pct": round(f["ebit"] / f["revenue"] * 100, 1),
        "net_margin_pct": round(f["net_income"] / f["revenue"] * 100, 1),
        "eps": round(f["net_income"] / c["shares"], 2),
        "dps": round(f["dividends"] / c["shares"], 2),
        "current_ratio": round(s["tca"] / s["tcl"], 2),
        "quick_ratio": round((s["tca"] - s["inv"]) / s["tcl"], 2),
        "debt_to_equity": round(debt / s["te"], 2),
        "total_debt": r1(debt),
        "net_debt": r1(debt - s["cash"]),
        "roe_pct": round(f["net_income"] / s["te"] * 100, 1),
        "roa_pct": round(f["net_income"] / s["ta"] * 100, 1),
        "interest_coverage_x": round(f["ebit"] / f["interest_exp"], 1),
        "free_cash_flow": r1(f["cfo"] - f["capex"]) if "cfo" in f else None,
    }


# Quarterly phasing (revenue weights and gross margins by quarter; Q4 is always the residual so quarters sum to the year)
Q_WEIGHTS = {2023: [.245, .255, .250, .250], 2024: [.238, .252, .252, .258]}
Q_GM = {2023: [.205, .190, .180, .165], 2024: [.205, .225, .240, .255]}
Q_KEYS = ("revenue", "gross_profit", "rd", "sga", "da", "interest_exp", "interest_inc")


def ops_val(c, i, yr):
    if yr == 2022:
        return c["ops22"][i]
    return c["ops"][i][1 if yr == 2023 else 2]


def build_quarters(c, m):
    out = {}
    for yr in (2023, 2024):
        f, p, w, gm = m["fs"][yr], c["years"][yr], Q_WEIGHTS[yr], Q_GM[yr]
        s0, s1 = m["bs"][yr - 1], m["bs"][yr]
        bl0, bl1 = ops_val(c, 1, yr - 1), ops_val(c, 1, yr)
        acc = {k: 0.0 for k in Q_KEYS + ("tax",)}
        qs = []
        for i in range(4):
            q = {}
            if i < 3:
                q["revenue"] = r1(f["revenue"] * w[i])
                q["gross_profit"] = r1(q["revenue"] * gm[i])
                q["rd"] = r1(q["revenue"] * p["rd"])
                q["sga"] = r1(q["revenue"] * p["sga"])
                for k in ("da", "interest_exp", "interest_inc"):
                    q[k] = r1(f[k] / 4)
            else:
                for k in Q_KEYS:
                    q[k] = r1(f[k] - acc[k])
            q["cogs"] = r1(q["revenue"] - q["gross_profit"])
            q["ebitda"] = r1(q["gross_profit"] - q["rd"] - q["sga"])
            q["ebit"] = r1(q["ebitda"] - q["da"])
            q["pbt"] = r1(q["ebit"] - q["interest_exp"] + q["interest_inc"])
            q["tax"] = r1(q["pbt"] * p["tax"]) if i < 3 else r1(f["tax"] - acc["tax"])
            q["net_income"] = r1(q["pbt"] - q["tax"])
            for k in acc:
                acc[k] = r1(acc[k] + q[k])
            fr = (i + 1) / 4
            q["cash"] = s1["cash"] if i == 3 else r1(s0["cash"] + (s1["cash"] - s0["cash"]) * fr)
            d0, d1 = s0["std"] + s0["ltd"], s1["std"] + s1["ltd"]
            q["debt"] = r1(d1) if i == 3 else r1(d0 + (d1 - d0) * fr)
            q["backlog"] = bl1 if i == 3 else r1(bl0 + (bl1 - bl0) * fr)
            qs.append(q)
        for k in ("revenue", "gross_profit", "ebit", "net_income", "ebitda"):
            assert abs(sum(x[k] for x in qs) - f[k]) < 0.05, (yr, k)
        out[yr] = qs
    return out


def build_company(c):
    opening = opening_state(c)
    state, rev = opening, c["rev0"]
    out = {"fs": {}, "bs": {}, "opening": dict(opening)}
    if 2022 in c["years"]:  # FY2022 income statement + closing balance sheet (no cash flow)
        out["fs"][2022] = income(opening, c["rev_2021"], c["years"][2022])
        out["bs"][2022] = opening
    for yr in (2023, 2024):
        f, s = step(c, state, rev, c["years"][yr])
        out["fs"][yr], out["bs"][yr] = f, s
        state, rev = s, f["revenue"]
    out["ratios"] = {}
    for yr in sorted(out["fs"]):
        prev_rev = out["fs"][yr - 1]["revenue"] if (yr - 1) in out["fs"] else (c["rev0"] if yr == 2023 else c.get("rev_2021"))
        out["ratios"][yr] = ratios_for(c, out["fs"][yr], out["bs"].get(yr, opening), prev_rev)
    if 2022 in c["years"]:
        out["quarters"] = build_quarters(c, out)
    return out


def seg_share(c, name, yr):
    if yr == 2022:
        return c["seg22"][name]
    for n, (a23, a24) in c["segments"]:
        if n == name:
            return a23 if yr == 2023 else a24


def segs(c, yr):
    f = c["model"]["fs"][yr]
    return [(n, r1(f["revenue"] * seg_share(c, n, yr))) for n, _ in c["segments"]]


def emp(c, yr):
    return {2022: c.get("emp22"), 2023: c["employees"][0], 2024: c["employees"][1]}[yr]


for _c in COMPANIES:
    _c["model"] = build_company(_c)


# --------------------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------------------
def num(x, dp=1):
    if x is None:
        return "-"
    s = f"{abs(x):,.{dp}f}"
    return f"({s})" if x < 0 else s


def money(x):
    return f"USD {abs(x):,.1f} million" if x >= 0 else f"negative USD {abs(x):,.1f} million"


def pct_change(a, b):
    return (a / b - 1) * 100 if b else 0.0


ss = getSampleStyleSheet()
NAVY = colors.HexColor("#1F3A5F")
LIGHT = colors.HexColor("#E8EEF5")
H1 = ParagraphStyle("H1", parent=ss["Heading1"], textColor=NAVY, fontSize=18, spaceAfter=8)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], textColor=NAVY, fontSize=13, spaceBefore=10, spaceAfter=5)
BODY = ParagraphStyle("B", parent=ss["BodyText"], fontSize=10, leading=14, spaceAfter=6)
SMALL = ParagraphStyle("S", parent=BODY, fontSize=8, leading=10, textColor=colors.grey)
TITLE = ParagraphStyle("T", parent=ss["Title"], textColor=NAVY, fontSize=28, leading=34)
SUB = ParagraphStyle("Sub", parent=ss["Title"], fontSize=15, leading=20, textColor=colors.HexColor("#444444"))


def P(t, st=BODY):
    return Paragraph(escape(t), st)


def table(rows, widths, header=True, bold_rows=(), total_rows=()):
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    st = [("FONTSIZE", (0, 0), (-1, -1), 9), ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7F9FC")]),
          ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#CCCCCC")),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
               ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    for r in bold_rows:
        st += [("FONTNAME", (0, r), (-1, r), "Helvetica-Bold"), ("BACKGROUND", (0, r), (-1, r), LIGHT)]
    for r in total_rows:
        st += [("FONTNAME", (0, r), (-1, r), "Helvetica-Bold"), ("LINEABOVE", (0, r), (-1, r), 0.8, colors.black)]
    t.setStyle(TableStyle(st))
    return t


def make_doc(path, company, doc_title):
    def deco(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.grey)
        canvas.drawString(2 * cm, 1.2 * cm, f"{company['name']} - {doc_title}")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.drawCentredString(A4[0] / 2, A4[1] - 1.1 * cm,
                                 "FICTITIOUS DOCUMENT - synthetic data created for educational purposes only")
        canvas.restoreState()

    doc = BaseDocTemplate(path, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm,
                          bottomMargin=2 * cm, title=f"{company['name']} - {doc_title}", author=company["name"])
    doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width,
                                                             doc.height, id="f")], onPage=deco)])
    return doc


W2 = [9 * cm, 4 * cm, 4 * cm]


# --------------------------------------------------------------------------------------
# Statement tables
# --------------------------------------------------------------------------------------
def income_table(c, Y):
    f4, f3 = c["model"]["fs"][Y], c["model"]["fs"][Y - 1]
    ratios = c["model"]["ratios"]
    rows = [["USD millions", f"FY{Y}", f"FY{Y - 1}"]]

    def add(label, key, neg=False):
        rows.append([label, num(-f4[key] if neg else f4[key]), num(-f3[key] if neg else f3[key])])

    add("Revenue", "revenue"); add("Cost of goods sold", "cogs", True); add("Gross profit", "gross_profit")
    if c["years"][Y]["rd"] > 0:
        add("Research and development", "rd", True)
    add("Selling, general and administrative", "sga", True)
    add("EBITDA", "ebitda"); add("Depreciation and amortisation", "da", True)
    add("Operating profit (EBIT)", "ebit"); add("Interest expense", "interest_exp", True)
    add("Interest income", "interest_inc"); add("Profit before tax", "pbt")
    add("Income tax (expense) / benefit", "tax", True); add("Net income", "net_income")
    rows.append(["Basic earnings per share (USD)", f"{ratios[Y]['eps']:.2f}", f"{ratios[Y - 1]['eps']:.2f}"])
    rows.append(["Weighted average shares (millions)", f"{c['shares']:.1f}", f"{c['shares']:.1f}"])
    bold = [i for i, r in enumerate(rows) if r[0] in ("Gross profit", "Operating profit (EBIT)", "Net income",
                                                      "Profit before tax", "EBITDA")]
    return table(rows, W2, bold_rows=bold)


def balance_table(c, Y):
    s4, s3 = c["model"]["bs"][Y], c["model"]["bs"][Y - 1]
    rows = [["USD millions", f"31 Dec {Y}", f"31 Dec {Y - 1}"]]
    bold, tot = [], []

    def add(label, key, kind=None):
        rows.append([label, num(s4[key]), num(s3[key])])
        if kind == "bold":
            bold.append(len(rows) - 1)
        if kind == "tot":
            tot.append(len(rows) - 1)

    def head(label):
        rows.append([label, "", ""]); bold.append(len(rows) - 1)

    head("ASSETS")
    add("Cash and cash equivalents", "cash"); add("Trade receivables", "ar"); add("Inventories", "inv")
    add("Other current assets", "oca"); add("Total current assets", "tca", "tot")
    add("Property, plant and equipment (net)", "ppe"); add("Goodwill and intangible assets", "intang")
    add("Total non-current assets", "tnca", "tot"); add("TOTAL ASSETS", "ta", "bold")
    head("LIABILITIES")
    add("Trade payables", "ap"); add("Accrued expenses and deferred revenue", "accr")
    add("Short-term debt and current portion of long-term debt", "std")
    add("Total current liabilities", "tcl", "tot"); add("Long-term debt", "ltd")
    add("TOTAL LIABILITIES", "tl", "bold")
    head("SHAREHOLDERS' EQUITY")
    add("Share capital and additional paid-in capital", "share_cap"); add("Retained earnings", "re")
    add("Total shareholders' equity", "te", "tot"); add("TOTAL LIABILITIES AND EQUITY", "tle", "bold")
    return table(rows, W2, bold_rows=bold, total_rows=tot)


def cashflow_table(c, Y):
    f4, f3 = c["model"]["fs"][Y], c["model"]["fs"][Y - 1]
    has_prev = "cfo" in f3
    rows = [["USD millions", f"FY{Y}", f"FY{Y - 1}"]]
    bold = []

    def add(label, fn, b=False):
        rows.append([label, num(fn(f4)), num(fn(f3)) if has_prev else "-"])
        if b:
            bold.append(len(rows) - 1)

    add("Net income", lambda f: f["net_income"]); add("Depreciation and amortisation", lambda f: f["da"])
    add("Change in trade receivables", lambda f: -f["d_ar"]); add("Change in inventories", lambda f: -f["d_inv"])
    add("Change in other current assets", lambda f: -f["d_oca"]); add("Change in trade payables", lambda f: f["d_ap"])
    add("Change in accrued expenses and deferred revenue", lambda f: f["d_accr"])
    add("Net cash from operating activities", lambda f: f["cfo"], True)
    add("Capital expenditure", lambda f: -f["capex"])
    add("Net cash used in investing activities", lambda f: f["cfi"], True)
    add("Net borrowings / (repayments) of debt", lambda f: f["net_borrow"])
    add("Dividends paid", lambda f: -f["dividends"])
    add("Net cash from / (used in) financing activities", lambda f: f["cff"], True)
    add("Net change in cash", lambda f: f["net_cash_change"], True)
    rows.append(["Cash at beginning of year", num(c["model"]["bs"][Y - 1]["cash"]),
                 num(c["model"]["bs"][Y - 2]["cash"]) if (Y - 2) in c["model"]["bs"] else "-"])
    rows.append(["Cash at end of year", num(c["model"]["bs"][Y]["cash"]), num(c["model"]["bs"][Y - 1]["cash"])])
    bold.append(len(rows) - 1)
    return table(rows, W2, bold_rows=bold)


# --------------------------------------------------------------------------------------
# Annual report (any fiscal year with a prior-year comparative)
# --------------------------------------------------------------------------------------
def fmt_ops(v):
    return f"{v:,}" if isinstance(v, int) else f"{v:,.1f}"


def ni_phrase(cur, prev, P0):
    if cur >= 0 and prev >= 0:
        return f"net income of {money(cur)}, compared with {money(prev)} in FY{P0}"
    if cur >= 0 > prev:
        return f"net income of {money(cur)}, a recovery from a net loss of {money(abs(prev))} in FY{P0}"
    return f"a net loss of {money(abs(cur))}, compared with net income of {money(prev)} in FY{P0}"


def build_annual_report(c, Y):
    P0 = Y - 1
    m = c["model"]; f4, f3 = m["fs"][Y], m["fs"][P0]; s4, s3 = m["bs"][Y], m["bs"][P0]
    r4, r3 = m["ratios"][Y], m["ratios"][P0]; p4 = c["years"][Y]
    drivers = c.get("drivers_by", {}).get(Y, c["drivers"])
    strategy = c.get("strategy_by", {}).get(Y, c["strategy"])
    outlook = c.get("outlook_by", {}).get(Y, c["outlook"])
    path = os.path.join(AR_DIR, f"{c['key']}_annual_report_FY{Y}.pdf")
    doc = make_doc(path, c, f"Annual Report {Y}")
    growth = pct_change(f4["revenue"], f3["revenue"])
    S = [Spacer(1, 5 * cm), P(c["name"], TITLE), P(f"Annual Report {Y}", SUB),
         P(f"For the fiscal year ended 31 December {Y}", SUB), Spacer(1, 2 * cm),
         P(f"Sector: {c['sector']}", SUB), P(f"Headquarters: {c['hq']}", SUB), Spacer(1, 3 * cm),
         P("This is a fictitious annual report generated for a training capstone. Company names, people and "
           "figures are invented and bear no relation to any real organisation.", SMALL), PageBreak()]
    # Chair letter
    headline = c.get("headline_by", {}).get(Y, f"Fiscal {Y} was a defining year for {c['short']}.")
    if f4["dividends"] > 0:
        div_txt = (f"the Board declared dividends totalling {money(f4['dividends'])}, equal to USD {r4['dps']:.2f} per share"
                   + (", reinstating the dividend that was suspended in FY2023." if f3["dividends"] == 0 else "."))
    elif f3["dividends"] > 0:
        div_txt = (f"the Board suspended the dividend (FY{P0}: {money(f3['dividends'])}, USD {r3['dps']:.2f} per share) "
                   f"to protect liquidity while the business is restructured.")
    else:
        div_txt = "the Board did not declare a dividend for the year, preferring to reinvest in the business."
    cfo_prev = f" (FY{P0}: {money(f3['cfo'])})" if "cfo" in f3 else ""
    S += [P("Letter from the Chair", H1), P("Dear Shareholders,"),
          P(f"{headline} Revenue was {money(f4['revenue'])}, {'an increase' if growth >= 0 else 'a decrease'} of "
            f"{abs(growth):.1f}% on FY{P0}, and we reported {ni_phrase(f4['net_income'], f3['net_income'], P0)}. "
            f"Earnings per share were USD {r4['eps']:.2f} (FY{P0}: USD {r3['eps']:.2f})."),
          P(f"Operating cash flow was {money(f4['cfo'])} and free cash flow, defined as operating cash flow less capital "
            f"expenditure, was {money(r4['free_cash_flow'])}. We ended the year with cash of {money(s4['cash'])} and "
            f"total debt of {money(r4['total_debt'])}."),
          P("Dividend: " + div_txt),
          P("On behalf of the Board, I thank our employees, customers and shareholders for their continued trust."),
          P(f"{c['chair']}, Chair of the Board"), PageBreak()]
    # Business overview
    about = c["about"]
    if Y == 2023 and "plants_note_by" in c:
        about = c["plants_note_by"][2023]
    S += [P("Business Overview", H1), P(about), P("Strategic priorities", H2)]
    S += [P(f"{i + 1}. {t}") for i, t in enumerate(strategy)]
    S += [P("Operating highlights", H2)]
    rows = [["Metric", f"FY{Y}", f"FY{P0}"]] + [[l, fmt_ops(ops_val(c, i, Y)), fmt_ops(ops_val(c, i, P0))]
                                                  for i, (l, _, _, _) in enumerate(c["ops"])]
    rows.append(["Employees at year end", f"{emp(c, Y):,}", f"{emp(c, P0):,}"])
    S += [table(rows, W2), Spacer(1, .4 * cm),
          P(f"Leadership: Chief Executive Officer {c['ceo']}; Chief Financial Officer {c['cfo']}; Chair {c['chair']}. "
            f"External auditor: {c['auditor']}."), PageBreak()]
    # Highlights
    def chg(a, b):
        return f"{pct_change(a, b):+.1f}%" if b > 0 else "n/m"
    hl = [["USD millions unless stated", f"FY{Y}", f"FY{P0}", "Change"],
          ["Revenue", num(f4["revenue"]), num(f3["revenue"]), f"{growth:+.1f}%"],
          ["Gross profit", num(f4["gross_profit"]), num(f3["gross_profit"]), chg(f4["gross_profit"], f3["gross_profit"])],
          ["EBITDA", num(f4["ebitda"]), num(f3["ebitda"]), chg(f4["ebitda"], f3["ebitda"])],
          ["Operating profit (EBIT)", num(f4["ebit"]), num(f3["ebit"]), chg(f4["ebit"], f3["ebit"])],
          ["Net income", num(f4["net_income"]), num(f3["net_income"]), chg(f4["net_income"], f3["net_income"])],
          ["Basic EPS (USD)", f"{r4['eps']:.2f}", f"{r3['eps']:.2f}", ""],
          ["Dividend per share (USD)", f"{r4['dps']:.2f}", f"{r3['dps']:.2f}", ""],
          ["Operating cash flow", num(f4["cfo"]), num(f3.get("cfo")), ""],
          ["Free cash flow", num(r4["free_cash_flow"]), num(r3["free_cash_flow"]), ""],
          ["Total debt", num(r4["total_debt"]), num(r3["total_debt"]), ""],
          ["Net debt", num(r4["net_debt"]), num(r3["net_debt"]), ""]]
    S += [P("Financial Highlights", H1), table(hl, [7 * cm, 3.3 * cm, 3.3 * cm, 3.4 * cm]), Spacer(1, .4 * cm),
          P("Key ratios", H2)]
    rt = [["Ratio", f"FY{Y}", f"FY{P0}"]]
    for lab, key, fmt in [("Gross margin (%)", "gross_margin_pct", "{:.1f}"), ("EBITDA margin (%)", "ebitda_margin_pct", "{:.1f}"),
                          ("Operating margin (%)", "operating_margin_pct", "{:.1f}"), ("Net margin (%)", "net_margin_pct", "{:.1f}"),
                          ("Return on equity (%)", "roe_pct", "{:.1f}"), ("Return on assets (%)", "roa_pct", "{:.1f}"),
                          ("Current ratio (x)", "current_ratio", "{:.2f}"), ("Quick ratio (x)", "quick_ratio", "{:.2f}"),
                          ("Debt-to-equity (x)", "debt_to_equity", "{:.2f}"),
                          ("Interest coverage (EBIT / interest expense, x)", "interest_coverage_x", "{:.1f}")]:
        rt.append([lab, fmt.format(r4[key]), fmt.format(r3[key])])
    S += [table(rt, W2),
          P("Definitions: Free cash flow = net cash from operating activities minus capital expenditure. "
            "Net debt = short-term debt plus long-term debt minus cash. Return on equity = net income divided by year-end "
            "shareholders' equity. n/m = not meaningful.", SMALL), PageBreak()]
    # MD&A
    nd_dir = "increased" if r4["net_debt"] > r3["net_debt"] else "decreased"
    S += [P("Management Discussion and Analysis", H1), P("Revenue", H2),
          P(f"Revenue {'increased' if growth >= 0 else 'decreased'} {abs(growth):.1f}% to {money(f4['revenue'])} "
            f"(FY{P0}: {money(f3['revenue'])}), reflecting {drivers[0]}."),
          P("Profitability", H2),
          P(f"Gross margin was {r4['gross_margin_pct']:.1f}% compared with {r3['gross_margin_pct']:.1f}% a year earlier, "
            f"reflecting {drivers[1]}. Operating profit was {money(f4['ebit'])} (FY{P0}: {money(f3['ebit'])}), an "
            f"operating margin of {r4['operating_margin_pct']:.1f}%. Net interest cost was "
            f"{money(f4['interest_exp'] - f4['interest_inc'])}. The effective tax rate was {p4['tax'] * 100:.0f}%.")]
    if p4["rd"] > 0:
        S += [P(f"Research and development expense was {money(f4['rd'])}, or {p4['rd'] * 100:.1f}% of revenue "
                f"(FY{P0}: {money(f3['rd'])}).")]
    S += [P("Cash flow and capital allocation", H2),
          P(f"Net cash from operating activities was {money(f4['cfo'])}{cfo_prev}. Capital expenditure "
            f"was {money(f4['capex'])}, producing free cash flow of {money(r4['free_cash_flow'])}. "
            f"Net debt {nd_dir} to {money(r4['net_debt'])} from {money(r3['net_debt'])}."),
          P("Financial position", H2),
          P(f"Total assets were {money(s4['ta'])} and shareholders' equity was {money(s4['te'])}. The current ratio was "
            f"{r4['current_ratio']:.2f} and debt-to-equity was {r4['debt_to_equity']:.2f}. Interest was covered "
            f"{r4['interest_coverage_x']:.1f} times by operating profit."),
          P("Segment performance", H2)]
    seg_rows = [["Segment revenue (USD millions)", f"FY{Y}", f"FY{P0}", "Change"]]
    for (name, v4), (_, v3) in zip(segs(c, Y), segs(c, P0)):
        seg_rows.append([name, num(v4), num(v3), f"{pct_change(v4, v3):+.1f}%"])
    S += [table(seg_rows, [7 * cm, 3.3 * cm, 3.3 * cm, 3.4 * cm]),
          P("Segment revenues are rounded and may not sum exactly to consolidated revenue.", SMALL), PageBreak()]
    S += [P("Principal Risks and Uncertainties", H1)]
    for t, d in c["risks"]:
        S += [P(t, H2), P(d)]
    S += [PageBreak(),
          P("Consolidated Income Statement", H1), P("For the years ended 31 December", SMALL), income_table(c, Y),
          Spacer(1, .5 * cm), P("Consolidated Balance Sheet", H1), P("As at 31 December", SMALL), balance_table(c, Y),
          PageBreak(), P("Consolidated Cash Flow Statement", H1), P("For the years ended 31 December", SMALL),
          cashflow_table(c, Y)]
    if "cfo" not in f3:
        S += [P(f"Cash flow statement comparatives for FY{P0} are not presented in this report.", SMALL)]
    S += [PageBreak(), P("Notes to the Financial Statements", H1), P("Note 1 - Basis of preparation", H2),
          P("The consolidated financial statements are presented in US dollars, in millions unless stated otherwise, and "
            "are prepared on a historical cost basis. This is a fictitious report."),
          P("Note 2 - Debt", H2)]
    debt_rows = [["Instrument (USD millions)", f"31 Dec {Y}", f"31 Dec {P0}"]]
    for name, share in c["debt_split"]:
        debt_rows.append([name, num(r1(s4["ltd"] * share)), num(r1(s3["ltd"] * share))])
    debt_rows.append(["Total long-term debt", num(s4["ltd"]), num(s3["ltd"])])
    debt_rows.append(["Short-term debt and current portion", num(s4["std"]), num(s3["std"])])
    debt_rows.append(["Total debt", num(r4["total_debt"]), num(r3["total_debt"])])
    tax_prev = c["years"][P0]["tax"] * 100
    f3tax = f"a benefit of {money(abs(f3['tax']))}" if f3["tax"] < 0 else money(f3["tax"])
    f4tax = f"a benefit of {money(abs(f4['tax']))}" if f4["tax"] < 0 else money(f4["tax"])
    S += [table(debt_rows, W2, bold_rows=[len(debt_rows) - 1]),
          P(f"The weighted average interest rate on borrowings was {p4['rate'] * 100:.1f}% in FY{Y}."),
          P("Note 3 - Income tax", H2),
          P(f"The effective tax rate was {p4['tax'] * 100:.0f}% in FY{Y} and {tax_prev:.0f}% in FY{P0}. "
            f"Income tax in FY{Y} was {f4tax} and in FY{P0} was {f3tax}."),
          P("Note 4 - Earnings per share", H2),
          P(f"Basic EPS is net income divided by {c['shares']:.0f} million weighted average shares outstanding. There were no "
            f"dilutive instruments in either year."),
          P("Note 5 - Dividends", H2),
          P(f"Dividends paid were {money(f4['dividends'])} in FY{Y} and {money(f3['dividends'])} in FY{P0}."),
          P("Note 6 - Events after the reporting date", H2),
          P(c.get("events_by", {}).get(Y, f"No material events occurred between 31 December {Y} and the date these statements were approved by the Board.")),
          P("Outlook", H2), P(outlook),
          P("Auditor's report (summary)", H2),
          P(f"{c['auditor']} has issued an unmodified opinion that the consolidated financial statements present fairly, in all "
            f"material respects, the financial position of {c['name']} as at 31 December {Y}. This is a fictitious statement.")]
    doc.build(S)
    return path


def build_balance_sheet(c, Y):
    m = c["model"]; r4, r3 = m["ratios"][Y], m["ratios"][Y - 1]
    path = os.path.join(BS_DIR, f"{c['key']}_balance_sheet_31Dec{Y}.pdf")
    doc = make_doc(path, c, f"Balance Sheet 31 December {Y}")
    S = [P(c["name"], H1), P(f"Consolidated Balance Sheet as at 31 December {Y}", H2),
         P(f"USD millions. Comparative figures as at 31 December {Y - 1}. Unaudited management summary.", SMALL),
         balance_table(c, Y), Spacer(1, .5 * cm), P("Liquidity and leverage snapshot", H2)]
    snap = [["Measure", f"31 Dec {Y}", f"31 Dec {Y - 1}"],
            ["Current ratio (x)", f"{r4['current_ratio']:.2f}", f"{r3['current_ratio']:.2f}"],
            ["Quick ratio (x)", f"{r4['quick_ratio']:.2f}", f"{r3['quick_ratio']:.2f}"],
            ["Debt-to-equity (x)", f"{r4['debt_to_equity']:.2f}", f"{r3['debt_to_equity']:.2f}"],
            ["Total debt (USD millions)", num(r4["total_debt"]), num(r3["total_debt"])],
            ["Net debt (USD millions)", num(r4["net_debt"]), num(r3["net_debt"])]]
    S += [table(snap, W2),
          P("Notes: Net debt = short-term debt plus long-term debt less cash and cash equivalents. Quick ratio = (current assets "
            "less inventories) divided by current liabilities.", SMALL)]
    doc.build(S)
    return path


# --------------------------------------------------------------------------------------
# Quarterly results releases
# --------------------------------------------------------------------------------------
QDATES = {2023: ["25 April 2023", "25 July 2023", "24 October 2023", "14 February 2024"],
          2024: ["23 April 2024", "23 July 2024", "22 October 2024", "12 February 2025"]}
QEND = ["31 March", "30 June", "30 September", "31 December"]


def q_ytd(qs, i):
    return {k: r1(sum(x[k] for x in qs[:i + 1])) for k in ("revenue", "gross_profit", "ebitda", "ebit", "net_income")}


def build_quarterly(c, Y, i):
    qs = c["model"]["quarters"]; q = qs[Y][i]; qp = qs[Y - 1][i] if (Y - 1) in qs else None
    n = i + 1
    path = os.path.join(QR_DIR, f"{c['key']}_Q{n}_FY{Y}_results.pdf")
    doc = make_doc(path, c, f"Q{n} FY{Y} Results")
    cols = [(f"Q{n} FY{Y}", q)]
    if qp:
        cols.append((f"Q{n} FY{Y - 1}", qp))
    if n > 1:
        cols.append((f"YTD FY{Y}", q_ytd(qs[Y], i)))
        if qp:
            cols.append((f"YTD FY{Y - 1}", q_ytd(qs[Y - 1], i)))
    header = ["USD millions"] + [t for t, _ in cols] + (["Change (qtr)"] if qp else [])
    rows = [header]
    for lab, key in [("Revenue", "revenue"), ("Gross profit", "gross_profit"), ("EBITDA", "ebitda"),
                     ("Operating profit (EBIT)", "ebit"), ("Net income", "net_income")]:
        row = [lab] + [num(d[key]) for _, d in cols]
        if qp:
            row.append(f"{pct_change(q[key], qp[key]):+.1f}%" if qp[key] > 0 else "n/m")
        rows.append(row)
    row = ["Gross margin (%)"] + [f"{d['gross_profit'] / d['revenue'] * 100:.1f}" for _, d in cols]
    if qp:
        row.append(f"{(q['gross_profit'] / q['revenue'] - qp['gross_profit'] / qp['revenue']) * 100:+.1f} pp")
    rows.append(row)
    row = ["Operating margin (%)"] + [f"{d['ebit'] / d['revenue'] * 100:.1f}" for _, d in cols]
    if qp:
        row.append(f"{(q['ebit'] / q['revenue'] - qp['ebit'] / qp['revenue']) * 100:+.1f} pp")
    rows.append(row)
    row = ["Basic EPS (USD)"] + [f"{d['net_income'] / c['shares']:.2f}" for _, d in cols]
    if qp:
        row.append("")
    rows.append(row)
    ncols = len(header) - 1
    widths = [4.6 * cm] + [(doc.width - 4.6 * cm) / ncols] * ncols
    prev_end = c["model"]["bs"][Y - 1]
    prev_debt = prev_end["std"] + prev_end["ltd"]
    snap = [[f"Balance sheet items (USD m)", f"{QEND[i]} {Y}", f"31 Dec {Y - 1}"],
            ["Cash and cash equivalents", num(q["cash"]), num(prev_end["cash"])],
            ["Total debt", num(q["debt"]), num(r1(prev_debt))],
            ["Net debt", num(r1(q["debt"] - q["cash"])), num(r1(prev_debt - prev_end["cash"]))],
            ["Order backlog", num(q["backlog"]), num(ops_val(c, 1, Y - 1))]]
    commentary = c["q_commentary"][Y][i]
    ret = r1(q["gross_profit"]) / q["revenue"] * 100
    S = [P(c["name"], H1), P(f"Results for the quarter ended {QEND[i]} {Y} (Q{n} FY{Y})", H2),
         P(f"Released on {QDATES[Y][i]}. Unaudited.", SMALL),
         P("Quarter highlights", H2),
         P(f"Revenue for the quarter was {money(q['revenue'])}"
           + (f", {'up' if q['revenue'] >= qp['revenue'] else 'down'} {abs(pct_change(q['revenue'], qp['revenue'])):.1f}% from {money(qp['revenue'])} in Q{n} FY{Y - 1}" if qp else "")
           + f". Gross margin was {ret:.1f}% and "
           + (f"net income was {money(q['net_income'])}." if q["net_income"] >= 0 else f"the net loss was {money(abs(q['net_income']))}.")),
         P(commentary), Spacer(1, .3 * cm), table(rows, widths),
         P("YTD = year to date. pp = percentage points. n/m = not meaningful. Quarterly figures are rounded and the four quarters "
           "sum to the full-year results in the annual report.", SMALL), Spacer(1, .4 * cm), table(snap, W2)]
    if n == 4:
        f = c["model"]["fs"][Y]
        S += [Spacer(1, .4 * cm), P("Full-year results", H2),
              P(f"For FY{Y}, revenue was {money(f['revenue'])}, gross profit {money(f['gross_profit'])}, EBITDA {money(f['ebitda'])} and "
                f"net income {money(f['net_income'])}. Operating cash flow was {money(f['cfo'])}.")]
    S += [P("Outlook", H2), P(c["q_outlook"][Y][i])]
    doc.build(S)
    return path


# --------------------------------------------------------------------------------------
# Earnings call transcripts (Q4 / full-year calls)
# --------------------------------------------------------------------------------------
def call_script(c, Y):
    m = c["model"]; f = m["fs"][Y]; fp = m["fs"][Y - 1]; r = m["ratios"][Y]; rp = m["ratios"][Y - 1]
    s = m["bs"][Y]; q4 = m["quarters"][Y][3]; q4p = m["quarters"][Y - 1][3] if (Y - 1) in m["quarters"] else None
    nd_ebitda = r["net_debt"] / f["ebitda"]
    gm_bp = round((r["gross_margin_pct"] - rp["gross_margin_pct"]) * 100)
    ceo, cfo = c["ceo"], c["cfo"]
    A1, A2, A3 = "Michael Brandt (Harlow Securities)", "Priya Venkataraman (Northgate Capital)", "James O'Leary (Stonebridge Research)"
    backlog, backlog_p = ops_val(c, 1, Y), ops_val(c, 1, Y - 1)
    if Y == 2024:
        date = "12 February 2025"
        L = [
            ("Operator", f"Good morning and welcome to the {c['name']} fourth-quarter and full-year 2024 earnings conference call. All participants are in listen-only mode. I will now hand over to Rachel Doyle, Head of Investor Relations."),
            ("Rachel Doyle (Head of Investor Relations)", "Thank you. With me today are Thomas Eriksen, our CEO, and Grace Nwosu, our CFO. Today's remarks include forward-looking statements, which are subject to risks described in our annual report. All figures are in US dollars unless stated. Thomas, please begin."),
            (ceo, f"Thank you, Rachel. 2024 was the year Granite returned to profit. Full-year revenue was USD {f['revenue']:,.1f} million, up {r['revenue_growth_pct']:.1f}%, and we reported net income of USD {f['net_income']:,.1f} million after a net loss of USD {abs(fp['net_income']):,.1f} million in 2023. Gross margin improved by about {gm_bp} basis points to {r['gross_margin_pct']:.1f}%, helped by lower steel costs, pricing and the savings from our plant consolidation."),
            (ceo, f"We completed both plant closures we announced last year: Dayton, Ohio finished in the third quarter and Sheffield in the United Kingdom in the fourth quarter. Together they deliver annualised savings of USD 38 million, of which USD 22 million was realised in 2024. We now operate {ops_val(c, 0, Y)} plants, down from {ops_val(c, 0, Y - 1)}."),
            (ceo, f"Order backlog ended the year at USD {backlog:,.1f} million, up {pct_change(backlog, backlog_p):.1f}% from USD {backlog_p:,.1f} million. On-time delivery improved to {ops_val(c, 2, Y)}% from {ops_val(c, 2, Y - 1)}%, and our safety incident rate fell to {ops_val(c, 3, Y)} per 200,000 hours. Grace will now take you through the financials."),
            (cfo, f"Thanks, Thomas. In the fourth quarter, revenue was USD {q4['revenue']:,.1f} million and gross margin was {q4['gross_profit'] / q4['revenue'] * 100:.1f}%, our highest of the year. Q4 net income was USD {q4['net_income']:,.1f} million."),
            (cfo, f"For the full year, EBITDA was USD {f['ebitda']:,.1f} million and operating profit USD {f['ebit']:,.1f} million, a {r['operating_margin_pct']:.1f}% margin. Operating cash flow was USD {f['cfo']:,.1f} million and, after capital expenditure of USD {f['capex']:,.1f} million, free cash flow was USD {r['free_cash_flow']:,.1f} million."),
            (cfo, f"We used that cash to repay USD {-f['net_borrow']:,.1f} million of debt. Total debt ended the year at USD {r['total_debt']:,.1f} million and net debt at USD {r['net_debt']:,.1f} million, which is {nd_ebitda:.1f} times EBITDA. We also reinstated the dividend, paying USD {f['dividends']:,.1f} million, or USD {r['dps']:.2f} per share."),
            (cfo, "On guidance for 2025: we expect revenue growth of 3% to 5% and a further gross margin improvement of 100 to 150 basis points. Capital expenditure should be about 3.0% of revenue, interest expense of roughly USD 85 million to USD 90 million, and an effective tax rate near 23%. In addition, the Board has approved prepaying USD 100 million of the senior secured term loan during 2025."),
            ("Operator", "We will now begin the question-and-answer session."),
            (A1, "Congratulations on the turnaround. How sustainable is the gross margin improvement if steel prices move back up?"),
            (ceo, "We have hedged about 60% of our expected 2025 steel needs, and most of our heavy equipment contracts carry price-adjustment clauses. We also expect mix to help as aftermarket services grow."),
            (A2, "On leverage, what is your target, and how should we think about the dividend?"),
            (cfo, f"Net debt to EBITDA is {nd_ebitda:.1f} times today. Our target is to be below 3.0 times by the end of 2026. The Board's intention is a payout of 20% to 25% of net income, with debt reduction taking priority over buybacks, which we are not considering."),
            (A3, "Can you talk about demand, and any exposure to tariffs?"),
            (ceo, "Demand in mining and energy is solid, which is why backlog is up. About 70% of our sales are to customers in North America, and most of our steel is sourced domestically, so direct tariff exposure is limited."),
            (A1, "What is the long-term plan for aftermarket services?"),
            (ceo, "Aftermarket services were 19% of revenue in 2024. Our target is 25% of revenue by 2027, because those revenues are steadier and carry higher margins."),
            (A2, "Any labour risks to flag?"),
            (ceo, "Several collective agreements expire in 2026. We plan to open negotiations in the second half of 2025 and do not expect disruption."),
            ("Operator", "That concludes the question-and-answer session. Thank you for joining; you may now disconnect."),
        ]
    else:
        date = "14 February 2024"
        L = [
            ("Operator", f"Good morning and welcome to the {c['name']} fourth-quarter and full-year 2023 earnings conference call. I will now hand over to Rachel Doyle, Head of Investor Relations."),
            ("Rachel Doyle (Head of Investor Relations)", "Thank you. With me are Thomas Eriksen, our CEO, and Grace Nwosu, our CFO. Today's remarks include forward-looking statements. All figures are in US dollars unless stated. Thomas?"),
            (ceo, f"Thank you, Rachel. 2023 was a difficult year. Revenue was USD {f['revenue']:,.1f} million, down {abs(r['revenue_growth_pct']):.1f}%, and we reported a net loss of USD {abs(f['net_income']):,.1f} million, compared with net income of USD {fp['net_income']:,.1f} million in 2022. Gross margin fell to {r['gross_margin_pct']:.1f}% from {rp['gross_margin_pct']:.1f}%."),
            (ceo, "Three things drove the result: weaker heavy equipment orders as customers deferred capital projects, higher steel and energy costs that we could not fully pass on, and one-off consolidation costs of USD 27 million that sit in cost of goods sold."),
            (ceo, "We have responded decisively. On 8 February the Board approved the closure of two plants, Dayton in Ohio and Sheffield in the United Kingdom, with production moving to existing sites. We expect annualised savings of USD 38 million once both are complete. We ended 2023 with " + f"{ops_val(c, 0, Y)} plants, and will end 2024 with 17."),
            (cfo, f"Thanks, Thomas. In the fourth quarter, revenue was USD {q4['revenue']:,.1f} million and gross margin was {q4['gross_profit'] / q4['revenue'] * 100:.1f}%. The quarterly net loss was USD {abs(q4['net_income']):,.1f} million."),
            (cfo, f"For the year, EBITDA was USD {f['ebitda']:,.1f} million and there was an operating loss of USD {abs(f['ebit']):,.1f} million. Operating cash flow was USD {f['cfo']:,.1f} million, capital expenditure was USD {f['capex']:,.1f} million and free cash flow was USD {r['free_cash_flow']:,.1f} million."),
            (cfo, f"We ended the year with cash of USD {s['cash']:,.1f} million and total debt of USD {r['total_debt']:,.1f} million, after drawing USD {f['net_borrow']:,.1f} million during the year. We also have an undrawn revolving credit facility of USD 300 million. To protect liquidity, the Board suspended the dividend in 2023."),
            (cfo, "For 2024, we expect revenue growth of 2% to 5%, gross margin recovering to above 21%, and capital expenditure of about 3% of revenue."),
            ("Operator", "We will now begin the question-and-answer session."),
            (A1, "Are you in compliance with your debt covenants, and when could the dividend return?"),
            (cfo, "We remain in compliance with all financial covenants and have headroom. The dividend will be reconsidered once margins have recovered and net debt is falling; we are not giving a date."),
            (A2, "How quickly will the plant closures show up in the margin?"),
            (ceo, "We expect roughly USD 20 million of savings to be realised in 2024, building to the full USD 38 million run rate in 2025."),
            (A3, f"Backlog looks lower. Is demand weakening further?"),
            (ceo, f"Backlog ended the year at USD {backlog:,.1f} million versus USD {backlog_p:,.1f} million a year earlier. We saw order intake stabilise in the fourth quarter, but customers remain cautious."),
            (A1, "What are you doing about steel costs?"),
            (ceo, "We are renegotiating supply contracts and adding price-adjustment clauses to new heavy equipment orders."),
            ("Operator", "That concludes the question-and-answer session. Thank you for joining."),
        ]
    return date, L


def build_call(c, Y):
    date, L = call_script(c, Y)
    path = os.path.join(CALL_DIR, f"{c['key']}_Q4_FY{Y}_earnings_call.pdf")
    doc = make_doc(path, c, f"Q4 FY{Y} Earnings Call Transcript")
    S = [P(c["name"], H1), P(f"Q4 and Full-Year FY{Y} Earnings Conference Call - Transcript", H2),
         P(f"Date: {date}. This is a fictitious transcript created for a training capstone.", SMALL), Spacer(1, .3 * cm)]
    for who, text in L:
        S.append(Paragraph(f"<b>{escape(who)}:</b> {escape(text)}", BODY))
    doc.build(S)
    return path


# --------------------------------------------------------------------------------------
# Structured outputs: CSV, KPI ground truth, Q&A test set
# --------------------------------------------------------------------------------------
def write_csv():
    labels = {"revenue": "Revenue", "cogs": "Cost of goods sold", "gross_profit": "Gross profit", "rd": "R&D",
              "sga": "SG&A", "da": "D&A", "ebitda": "EBITDA", "ebit": "Operating profit (EBIT)",
              "interest_exp": "Interest expense", "interest_inc": "Interest income", "pbt": "Profit before tax",
              "tax": "Income tax", "net_income": "Net income", "dividends": "Dividends", "capex": "Capital expenditure",
              "cfo": "Operating cash flow", "cfi": "Investing cash flow", "cff": "Financing cash flow"}
    bl = {"cash": "Cash", "ar": "Trade receivables", "inv": "Inventories", "oca": "Other current assets",
          "tca": "Total current assets", "ppe": "PP&E (net)", "intang": "Goodwill and intangibles",
          "ta": "Total assets", "ap": "Trade payables", "accr": "Accrued expenses and deferred revenue",
          "std": "Short-term debt", "tcl": "Total current liabilities", "ltd": "Long-term debt",
          "tl": "Total liabilities", "share_cap": "Share capital", "re": "Retained earnings",
          "te": "Total equity", "tle": "Total liabilities and equity"}
    with open(os.path.join(ROOT, "financial_statements.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["company", "fiscal_year", "statement", "line_item", "value_usd_millions"])
        for c in COMPANIES:
            for yr in sorted(c["model"]["fs"]):
                for k, lab in labels.items():
                    if k in c["model"]["fs"][yr]:
                        w.writerow([c["name"], yr, "Income/Cash flow", lab, c["model"]["fs"][yr][k]])
                for k, lab in bl.items():
                    w.writerow([c["name"], yr, "Balance sheet", lab, c["model"]["bs"][yr][k]])
    with open(os.path.join(ROOT, "quarterly_results.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["company", "fiscal_year", "quarter", "line_item", "value_usd_millions"])
        names = {"revenue": "Revenue", "cogs": "Cost of goods sold", "gross_profit": "Gross profit", "ebitda": "EBITDA",
                 "ebit": "Operating profit (EBIT)", "net_income": "Net income", "cash": "Cash (quarter-end)",
                 "debt": "Total debt (quarter-end)", "backlog": "Order backlog (quarter-end)"}
        for c in COMPANIES:
            for yr, qs in c["model"].get("quarters", {}).items():
                for i, q in enumerate(qs):
                    for k, lab in names.items():
                        w.writerow([c["name"], yr, f"Q{i + 1}", lab, q[k]])


def write_ground_truth():
    kpis = {}
    for c in COMPANIES:
        m = c["model"]; kpis[c["name"]] = {}
        for yr in sorted(m["fs"]):
            f, s, r = m["fs"][yr], m["bs"][yr], m["ratios"][yr]
            d = {"revenue": f["revenue"], "gross_profit": f["gross_profit"], "ebitda": f["ebitda"],
                 "operating_profit": f["ebit"], "net_income": f["net_income"], "eps": r["eps"], "dps": r["dps"],
                 "cash": s["cash"], "total_assets": s["ta"], "total_liabilities": s["tl"], "total_equity": s["te"],
                 "total_debt": r["total_debt"], "net_debt": r["net_debt"],
                 "gross_margin_pct": r["gross_margin_pct"], "operating_margin_pct": r["operating_margin_pct"],
                 "net_margin_pct": r["net_margin_pct"], "current_ratio": r["current_ratio"],
                 "debt_to_equity": r["debt_to_equity"], "roe_pct": r["roe_pct"],
                 "interest_coverage_x": r["interest_coverage_x"]}
            if "cfo" in f:
                d.update({"operating_cash_flow": f["cfo"], "capex": f["capex"], "free_cash_flow": r["free_cash_flow"]})
            kpis[c["name"]][f"FY{yr}"] = d
        for yr, qs in m.get("quarters", {}).items():
            kpis[c["name"]][f"quarterly_FY{yr}"] = {
                f"Q{i + 1}": {"revenue": q["revenue"], "gross_profit": q["gross_profit"], "net_income": q["net_income"],
                              "gross_margin_pct": round(q["gross_profit"] / q["revenue"] * 100, 1)}
                for i, q in enumerate(qs)}
    with open(os.path.join(GT_DIR, "kpis.json"), "w", encoding="utf-8") as fh:
        json.dump(kpis, fh, indent=2)


def write_qa():
    qa = []
    c = COMPANIES[0]; k = c["key"]; m = c["model"]
    AR24, AR23 = f"{k}_annual_report_FY2024.pdf", f"{k}_annual_report_FY2023.pdf"
    BS24, BS23 = f"{k}_balance_sheet_31Dec2024.pdf", f"{k}_balance_sheet_31Dec2023.pdf"
    QR = lambda y, i: f"{k}_Q{i}_FY{y}_results.pdf"
    CALL = lambda y: f"{k}_Q4_FY{y}_earnings_call.pdf"

    def add(cat, q, a, section, doc):
        qa.append({"id": f"Q{len(qa) + 1:03d}", "company": c["name"], "category": cat, "question": q,
                   "expected_answer": a, "source_section": section, "source_doc": doc})

    f4, f3, f2 = m["fs"][2024], m["fs"][2023], m["fs"][2022]
    s4, s3, s2 = m["bs"][2024], m["bs"][2023], m["bs"][2022]
    r4, r3, r2 = m["ratios"][2024], m["ratios"][2023], m["ratios"][2022]
    n = c["short"]
    g = pct_change(f4["revenue"], f3["revenue"])
    # ---- FY2024 annual report and balance sheet
    add("fact", f"What was {n}'s revenue in FY2024?", f"USD {f4['revenue']:,.1f} million", "Income Statement", AR24)
    add("fact", f"What was {n}'s net income in FY2024?", f"USD {f4['net_income']:,.1f} million", "Income Statement", AR24)
    add("fact", f"What were the basic earnings per share of {n} in FY2023?", f"USD {r3['eps']:.2f}", "Income Statement", AR24)
    add("fact", f"How much cash did {n} hold at 31 December 2024?", f"USD {s4['cash']:,.1f} million", "Balance Sheet", BS24)
    add("fact", f"What were {n}'s total assets at 31 December 2024?", f"USD {s4['ta']:,.1f} million", "Balance Sheet", BS24)
    add("fact", f"What was the net cash from operating activities of {n} in FY2024?", f"USD {f4['cfo']:,.1f} million", "Cash Flow Statement", AR24)
    add("fact", f"Who is the Chief Financial Officer of {n}?", c["cfo"], "Business Overview", AR24)
    add("fact", f"Who is the external auditor of {c['name']}?", c["auditor"], "Business Overview", AR24)
    add("fact", f"How many manufacturing plants did {n} operate at the end of FY2024?", f"{ops_val(c, 0, 2024)}", "Operating highlights", AR24)
    add("calculation", f"By what percentage did {n}'s revenue change from FY2023 to FY2024?", f"{g:+.1f}% (approx.)", "Income Statement", AR24)
    add("ratio", f"What was {n}'s gross margin in FY2024?", f"{r4['gross_margin_pct']:.1f}%", "Financial Highlights", AR24)
    add("ratio", f"What was {n}'s current ratio at the end of FY2024?", f"{r4['current_ratio']:.2f}", "Financial Highlights / Balance Sheet", BS24)
    add("ratio", f"What was {n}'s debt-to-equity ratio at the end of FY2024?", f"{r4['debt_to_equity']:.2f}", "Financial Highlights / Balance Sheet", BS24)
    add("calculation", f"What was {n}'s free cash flow in FY2024?", f"USD {r4['free_cash_flow']:,.1f} million (operating cash flow minus capex)", "Cash Flow Statement", AR24)
    add("calculation", f"Did {n}'s net debt increase or decrease in FY2024, and to what level?",
        f"{'Increase' if r4['net_debt'] > r3['net_debt'] else 'Decrease'}; net debt was USD {r4['net_debt']:,.1f} million (FY2023: {r3['net_debt']:,.1f})", "Financial Highlights", AR24)
    top = max(segs(c, 2024), key=lambda x: x[1])
    add("segment", f"Which was {n}'s largest segment by revenue in FY2024 and what was its revenue?", f"{top[0]}, USD {top[1]:,.1f} million", "Segment performance", AR24)
    add("summary", f"Summarise {n}'s FY2024 financial performance in a few sentences.",
        f"Revenue USD {f4['revenue']:,.1f}m ({g:+.1f}%), net income USD {f4['net_income']:,.1f}m after a FY2023 loss, gross margin {r4['gross_margin_pct']:.1f}%, free cash flow USD {r4['free_cash_flow']:,.1f}m, net debt USD {r4['net_debt']:,.1f}m.", "Letter from the Chair / MD&A", AR24)
    add("summary", f"What are the main risks that {n} identifies?", "; ".join(t for t, _ in c["risks"]), "Principal Risks", AR24)
    add("outlook", f"What outlook does {n} give for FY2025 in its annual report?", c["outlook"], "Notes / Outlook", AR24)
    # ---- year-over-year
    add("comparison", f"How did {n}'s net income in FY2024 compare with FY2023?",
        f"FY2024 USD {f4['net_income']:,.1f}m vs FY2023 USD {f3['net_income']:,.1f}m (change of USD {f4['net_income'] - f3['net_income']:,.1f}m)", "Income Statement", AR24)
    add("comparison", f"Did {n}'s gross margin improve or decline from FY2023 to FY2024?",
        f"{'Improved' if r4['gross_margin_pct'] > r3['gross_margin_pct'] else 'Declined'}: {r3['gross_margin_pct']:.1f}% to {r4['gross_margin_pct']:.1f}%", "Financial Highlights", AR24)
    fast = max(((nm, pct_change(v4, v3)) for (nm, v4), (_, v3) in zip(segs(c, 2024), segs(c, 2023))), key=lambda t: t[1])[0]
    add("comparison", f"Which of {n}'s segments grew the fastest in FY2024?", fast, "Segment performance", AR24)
    add("comparison", f"Did {n} pay a dividend in FY2023 and in FY2024?",
        f"FY2023: no (USD 0.0m, suspended); FY2024: yes (USD {f4['dividends']:,.1f}m)", "Notes / Cash Flow", AR24)
    # ---- FY2023 annual report and balance sheet
    add("fact", f"What was {n}'s revenue in FY2023?", f"USD {f3['revenue']:,.1f} million", "Income Statement", AR23)
    add("fact", f"What was {n}'s net result in FY2023?", f"Net loss of USD {abs(f3['net_income']):,.1f} million", "Income Statement", AR23)
    add("fact", f"What was {n}'s net income in FY2022?", f"USD {f2['net_income']:,.1f} million", "Income Statement (comparative)", AR23)
    add("fact", f"What happened to {n}'s dividend in FY2023?", f"It was suspended to protect liquidity (FY2022 dividends: USD {f2['dividends']:,.1f} million).", "Letter from the Chair", AR23)
    add("fact", f"What cash balance did {n} report at 31 December 2023?", f"USD {s3['cash']:,.1f} million", "Balance Sheet", BS23)
    add("fact", f"What were {n}'s total liabilities at 31 December 2022?", f"USD {s2['tl']:,.1f} million", "Balance Sheet (comparative)", BS23)
    add("fact", f"What post-balance-sheet event did {n} disclose in its FY2023 annual report?",
        "On 8 February 2024 the Board approved the closure of two plants, Dayton (Ohio) and Sheffield (UK).", "Note 6", AR23)
    add("outlook", f"What outlook did {n} give for FY2024 in its FY2023 annual report?", c["outlook_by"][2023], "Outlook", AR23)
    add("ratio", f"What was {n}'s gross margin in FY2022?", f"{r2['gross_margin_pct']:.1f}%", "Financial Highlights (comparative)", AR23)
    add("ratio", f"What was {n}'s interest coverage ratio in FY2023?", f"{r3['interest_coverage_x']:.1f}x (negative because operating profit was a loss)", "Financial Highlights", AR23)
    add("multi_document", f"By how much did {n}'s total debt fall between 31 December 2023 and 31 December 2024?",
        f"USD {r3['total_debt'] - r4['total_debt']:,.1f} million (from {r3['total_debt']:,.1f} to {r4['total_debt']:,.1f})", "Notes: Debt / Balance Sheets", f"{AR24}; {AR23}")
    # ---- Quarterly releases
    Q = m["quarters"]
    qq = lambda y, i: Q[y][i - 1]
    add("quarterly", f"What was {n}'s revenue in Q3 FY2024?", f"USD {qq(2024, 3)['revenue']:,.1f} million", "Results table", QR(2024, 3))
    add("quarterly", f"What was {n}'s net income in Q3 FY2024?", f"USD {qq(2024, 3)['net_income']:,.1f} million", "Results table", QR(2024, 3))
    add("quarterly", f"What was the gross margin in Q4 FY2024?", f"{qq(2024, 4)['gross_profit'] / qq(2024, 4)['revenue'] * 100:.1f}%", "Results table", QR(2024, 4))
    add("quarterly", f"What was year-to-date revenue at the end of Q2 FY2024?", f"USD {r1(qq(2024, 1)['revenue'] + qq(2024, 2)['revenue']):,.1f} million", "Results table (YTD)", QR(2024, 2))
    add("quarterly", f"How much cash did {n} have at 30 June 2024?", f"USD {qq(2024, 2)['cash']:,.1f} million", "Balance sheet items", QR(2024, 2))
    add("quarterly", f"What was the order backlog at 31 March 2024?", f"USD {qq(2024, 1)['backlog']:,.1f} million", "Balance sheet items", QR(2024, 1))
    add("quarterly", f"What was {n}'s gross margin in Q2 FY2023?", f"{qq(2023, 2)['gross_profit'] / qq(2023, 2)['revenue'] * 100:.1f}%", "Results table", QR(2023, 2))
    worst = min(range(1, 5), key=lambda i: qq(2023, i)["net_income"])
    add("quarterly", f"Which quarter of FY2023 had the lowest net income, and what was it?", f"Q{worst}, USD {qq(2023, worst)['net_income']:,.1f} million", "Results tables", "; ".join(QR(2023, i) for i in range(1, 5)))
    best = max(range(1, 5), key=lambda i: qq(2024, i)["gross_profit"] / qq(2024, i)["revenue"])
    add("quarterly", f"Which quarter of FY2024 had the highest gross margin?", f"Q{best}", "Results tables", "; ".join(QR(2024, i) for i in range(1, 5)))
    add("multi_document", f"Add up {n}'s quarterly revenue for FY2024. Does it match the annual report?",
        f"Sum of the four quarters is USD {r1(sum(x['revenue'] for x in Q[2024])):,.1f} million, equal to annual revenue of USD {f4['revenue']:,.1f} million.", "Quarterly results vs Income Statement", "; ".join(QR(2024, i) for i in range(1, 5)) + f"; {AR24}")
    add("quarterly", f"How did Q4 FY2024 revenue compare with Q4 FY2023?",
        f"USD {qq(2024, 4)['revenue']:,.1f}m vs USD {qq(2023, 4)['revenue']:,.1f}m ({pct_change(qq(2024, 4)['revenue'], qq(2023, 4)['revenue']):+.1f}%)", "Results table", QR(2024, 4))
    # ---- Earnings calls
    nd_ebitda = r4["net_debt"] / f4["ebitda"]
    add("transcript", "What annualised savings did management say the plant closures would deliver, and how much was realised in 2024?", "USD 38 million annualised; USD 22 million realised in 2024.", "CEO remarks", CALL(2024))
    add("transcript", "What capital expenditure level did the CFO guide for 2025?", "About 3.0% of revenue.", "CFO guidance", CALL(2024))
    add("transcript", "What leverage target did the CFO give?", f"Net debt to EBITDA below 3.0x by the end of 2026 (it was {nd_ebitda:.1f}x at the end of 2024).", "Q&A", CALL(2024))
    add("transcript", "What share of revenue is the aftermarket services target, and by when?", "25% of revenue by 2027 (19% in 2024).", "Q&A", CALL(2024))
    add("transcript", "How much of the term loan will be prepaid in 2025?", "USD 100 million of the senior secured term loan.", "CFO guidance", CALL(2024))
    add("transcript", "What proportion of expected 2025 steel needs has been hedged?", "About 60%.", "Q&A", CALL(2024))
    add("transcript", "Which analyst asked about the long-term plan for aftermarket services in the Q4 FY2024 call?", "Michael Brandt (Harlow Securities)", "Q&A", CALL(2024))
    add("transcript", "What one-off costs affected cost of goods sold in 2023?", "One-off consolidation costs of USD 27 million.", "CEO remarks", CALL(2023))
    add("transcript", "How large is the undrawn revolving credit facility mentioned in the FY2023 call?", "USD 300 million.", "CFO remarks", CALL(2023))
    add("transcript", "When did the Board approve the plant closures, and which plants were involved?", "8 February 2024; Dayton (Ohio) and Sheffield (UK).", "CEO remarks", f"{CALL(2023)}; {AR23}")
    # ---- Unanswerable
    add("unanswerable", f"What was the salary of {n}'s CEO in FY2024?", "NOT_IN_DOCUMENT - compensation is not disclosed; the assistant should say it cannot find this.", "-", "-")
    add("unanswerable", f"What is {n}'s share price today?", "NOT_IN_DOCUMENT - the documents contain no market price; the assistant should decline.", "-", "-")
    add("unanswerable", f"How many employees did {n} have in FY2019?", "NOT_IN_DOCUMENT - only FY2022 to FY2024 are covered.", "-", "-")
    # ---- Memory follow-ups
    add("memory_followup", f"(Turn 1) What was {n}'s revenue in FY2024?  (Turn 2) And what about the year before?",
        f"Turn 2 should resolve to FY2023 revenue: USD {f3['revenue']:,.1f} million", "Income Statement", AR24)
    add("memory_followup", f"(Turn 1) What is {n}'s current ratio?  (Turn 2) How does that compare with its quick ratio?",
        f"Current {r4['current_ratio']:.2f} vs quick {r4['quick_ratio']:.2f}", "Financial Highlights", AR24)
    add("memory_followup", f"(Turn 1) What was revenue in Q3 FY2024?  (Turn 2) And net income for that quarter?",
        f"Turn 2 should resolve to Q3 FY2024 net income: USD {qq(2024, 3)['net_income']:,.1f} million", "Results table", QR(2024, 3))
    with open(os.path.join(GT_DIR, "qa_testset.json"), "w", encoding="utf-8") as fh:
        json.dump(qa, fh, indent=2)
    with open(os.path.join(GT_DIR, "qa_testset.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(qa[0].keys())); w.writeheader(); w.writerows(qa)
    return len(qa)


README = """# Synthetic dataset - {name}

All documents are FICTITIOUS and generated by Source_Code/data_generation/generate_synthetic_data.py (deterministic).
Currency: USD millions. Fiscal year = calendar year.

| Folder / file | Documents | Purpose |
|---|---|---|
| Synthetic_Documents/annual_reports/ | Annual reports FY2023 and FY2024 | Narrative + statements: Q&A, summarisation, KPI extraction |
| Synthetic_Documents/balance_sheets/ | Balance sheets 31 Dec 2023 and 31 Dec 2024 | Short structured documents, ratio questions |
| Synthetic_Documents/quarterly_results/ | Q1-Q4 results releases for FY2023 and FY2024 (8 files) | Period-specific retrieval, YTD maths, multi-document questions |
| Synthetic_Documents/earnings_calls/ | Q4 / full-year call transcripts FY2023 and FY2024 | Conversational text; facts that appear only in the transcripts |
| financial_statements.csv, quarterly_results.csv | Structured numbers | Cross-checking and optional tool use |
| Ground_Truth/kpis.json | Expected KPI values | Scoring the KPI Extraction Agent |
| Ground_Truth/qa_testset.json / .csv | {nq} questions with expected answers and source document | Scoring the RAG chatbot |

Consistency guarantees: balance sheets balance; cash flow reconciles to the change in cash; the four quarters of each year
sum to the annual figures; FY2023 comparatives in the FY2024 report equal the FY2023 report's own figures.
"""


if __name__ == "__main__":
    for d in (AR_DIR, BS_DIR, QR_DIR, CALL_DIR, GT_DIR):
        for fn in os.listdir(d):
            os.remove(os.path.join(d, fn))
    for comp in COMPANIES:
        full = "quarters" in comp["model"]
        for Y in ((2023, 2024) if full else (2024,)):
            build_annual_report(comp, Y); build_balance_sheet(comp, Y)
        if full:
            for Y in (2023, 2024):
                for i in range(4):
                    build_quarterly(comp, Y, i)
                build_call(comp, Y)
    write_csv(); write_ground_truth()
    nq = write_qa() if "quarters" in COMPANIES[0]["model"] else 0
    with open(os.path.join(ROOT, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(README.format(name=COMPANIES[0]["name"], nq=nq))
    for d in (AR_DIR, BS_DIR, QR_DIR, CALL_DIR):
        print(os.path.relpath(d, ROOT), len(os.listdir(d)), "files")
    print("Q&A test questions:", nq)
    print("Done ->", ROOT)
