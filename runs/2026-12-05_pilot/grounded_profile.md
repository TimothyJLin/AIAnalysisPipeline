# Threat Actor Capability Assessment: Salt Typhoon

**Basis:** Seven verified claims (cap_02, 03, 04, 05, 06, 09, 15) drawn from four sources: CISA AA25-239A, Recorded Future (RedMike), Cisco Talos, and Trend Micro (Earth Estries 2023).
**Scope note:** The claims for RedMike (cap_04) and Earth Estries (cap_06) are written under those names. The verified claims do not themselves state that these are equivalent to Salt Typhoon, so they are treated as industry-reported and carry an attribution caveat. All qualifiers ("may," "likely," "believe") are preserved verbatim from the claims.

---

## 1. Strategic Intent

**No verified claim addresses Salt Typhoon's strategic intent, such as motivation, sponsorship, or targeting priorities.** None is inferred here.

The only claims that bear on the actor's goals are operational:
- The advisory states that "An established compromise by these APT actors will likely include recurring, large-scale exfiltration from the compromised network." [s01_cisa_aa25_239a, s01_cisa_aa25_239a__chunk_103] This is hedged "likely" and attributed to the authoring agency. It describes expected post-compromise behavior, not strategic purpose.
- The advisory states that the actors "continue to use many of the TTPs listed, but expect them to evolve when existing TTPs no longer achieve their goals." [s01_cisa_aa25_239a, s01_cisa_aa25_239a__chunk_12] The actors' goals are referenced but not defined.

---

## 2. Initial Access & Exploitation

| Finding | Qualifier / Attribution | Citation |
|---|---|---|
| RedMike conducted scanning and exploitation activity against Cisco IOS XE web UIs on six separate occasions between December 2024 and January 2025 (2024-12-04, 2024-12-10, 2024-12-17, 2024-12-24, 2025-01-13, 2025-01-23). The claim characterizes this as "a repeated, episodic operational cadence." MITRE T1190. | `confirmed_observed`; industry partner reported; calibrated probability 0.818 | [s05_recordedfuture_redmike, s05_recordedfuture_redmike__chunk_14] |
| "The APT actors will likely continue to adapt their tactics as new vulnerabilities are discovered and as targets implement mitigations, and will likely expand their use of existing vulnerabilities." | Hedged "likely"; forward-looking agency assessment, not confirmed fact | [s01_cisa_aa25_239a, s01_cisa_aa25_239a__chunk_13] |
| "Even if no longer used regularly, the actors may still use previous TTPs opportunistically in favorable conditions." | Hedged "may"; authoring agency | [s01_cisa_aa25_239a, s01_cisa_aa25_239a__chunk_12] |

**Assessment limits:**
- The only verified exploitation evidence is edge-device web UI exploitation (T1190) on Cisco IOS XE.
- The claims do not name specific CVEs.
- The actor-to-RedMike linkage is not established within the claims.

---

## 3. Operational Tradecraft & LOTL TTPs

- **Data staging:** The advisory says the APT actors "may use" internal FTP servers as staging areas prior to data exfiltration (T1074.002). [s01_cisa_aa25_239a, s01_cisa_aa25_239a__chunk_61] The source hedging is "unspecified," and the quote is "actors may use as staging areas prior to data exfiltration."
- **Exfiltration:** "An established compromise by these APT actors will likely include recurring, large-scale exfiltration from the compromised network" (T1041). [s01_cisa_aa25_239a, s01_cisa_aa25_239a__chunk_103] This is hedged "likely."
- **Machine-to-machine pivoting:** Salt Typhoon conducts "machine to machine" pivoting ("jumping") through compromised infrastructure (T1090). Cisco Talos states this "is likely conducted for a couple of reasons," and notes that "connections from this type of infrastructure are less likely to be flagged as suspicious by network defenders." [s06_talos_weathering_storm, s06_talos_weathering_storm__chunk_05] The claim text adds that the pivoting is likely done to move within trusted infrastructure where network communications might not otherwise be permitted, and to remain undetected. The attribution is analytic judgment.
- **Indicator removal and malware cycling (Earth Estries, caveated):** Trend Micro reports that Earth Estries regularly cleaned its existing backdoor at the end of each operational round and redeployed a new piece of malware for the next round (T1070). "We believe that they do this to reduce the risk of exposure and detection." [s08_trend_earth_estries_2023, s08_trend_earth_estries_2023__chunk_03] This is hedged "likely" and industry reported. The actor-name linkage is not established in the claims.
- **Adaptation:** The actors "continue to use many of the TTPs listed, but expect them to evolve when existing TTPs no longer achieve their goals." [s01_cisa_aa25_239a, s01_cisa_aa25_239a__chunk_12] The continued use of current TTPs is stated as observed. Future evolution is an agency expectation.

**Limits:** The claims contain no explicit living-off-the-land binary or native-tool usage. No LOTL-specific claim was verified, so none is asserted.

---

## 4. Infrastructure & Operational Capacity Tier (RAND OC1–OC5)

### Verified indicators relevant to capacity

| Indicator | Qualifier | Citation |
|---|---|---|
| "The cmd3 and cmd1 clients were likely written by the same developer since they have similar build path strings and code structure." The claim reads this as suggesting access to custom tool development resources (T1587.001). | Hedged "likely"; authoring agency; calibrated probability 0.83 | [s01_cisa_aa25_239a, s01_cisa_aa25_239a__chunk_75] |
| Recurring, large-scale exfiltration is expected from established compromises. | Hedged "likely" | [s01_cisa_aa25_239a, s01_cisa_aa25_239a__chunk_103] |
| Six exploitation occasions over about 2 months show a repeated, episodic cadence. | `confirmed_observed`; industry partner | [s05_recordedfuture_redmike, s05_recordedfuture_redmike__chunk_14] |
| Per-round backdoor cleanup and redeployment of new malware (Earth Estries, attribution caveat). | Hedged "likely" ("We believe") | [s08_trend_earth_estries_2023, s08_trend_earth_estries_2023__chunk_03] |
| Adaptation to new vulnerabilities and mitigations is expected. | Hedged "likely" | [s01_cisa_aa25_239a, s01_cisa_aa25_239a__chunk_13] |

### Tier assignment: **OC3, provisional, moderate-to-low confidence**

**Justification, limited to the verified claims:**
- Custom tooling is likely developed by a common developer [s01_cisa_aa25_239a, s01_cisa_aa25_239a__chunk_75]. This is more than the opportunistic, off-the-shelf use expected at OC1–OC2.
- The claims support repeated, sustained operations rather than one-off activity [s05_recordedfuture_redmike, s05_recordedfuture_redmike__chunk_14]. They also support deliberate operational security, namely cleanup and redeployment [s08_trend_earth_estries_2023, s08_trend_earth_estries_2023__chunk_03] and trusted-infrastructure pivoting [s06_talos_weathering_storm, s06_talos_weathering_storm__chunk_05].

**Why not OC4–OC5:** No verified claim establishes the following, so a higher tier would be extrapolation:
- state sponsorship, budget, or personnel scale
- zero-day development or use
- supply-chain compromise
- a dedicated, scaled operational organization

**Why not OC1–OC2:** The custom tool development and sustained cadence are inconsistent with ad hoc or purely opportunistic operations, although both rest on "likely" or caveated claims.

*Note: The tier is an analytic judgment derived from the claims, not a verified claim itself. It should be revised upward if evidence on resourcing, zero-day access, or organizational scale is verified.*

---

## 5. Explicit Evidence Gaps & Unobserved Capabilities

The following are **not supported by any verified claim** and should not be treated as observed or assessed:

1. **Strategic intent:** No claims on motivation, sponsor, tasking, or victim-selection logic (Section 1).
2. **Initial access breadth:** Only Cisco IOS XE web UI exploitation (T1190) is evidenced. No claims cover specific CVEs, phishing, credential-based access, or supply-chain vectors.
3. **Zero-day capability:** No verified claim indicates development or use of zero-days.
4. **LOTL specifics:** No claims name native binaries, scripts, or administrative tools used for living-off-the-land activity.
5. **Persistence and credential access:** No verified claims cover these tactics.
6. **Alias and attribution linkage:** The claims do not establish RedMike (cap_04) or Earth Estries (cap_06) as Salt Typhoon. Their findings should be treated as potentially applicable but unconfirmed for this actor.
7. **Hedged or unconfirmed behaviors:** The following are not confirmed as occurring in any specific intrusion:
   - FTP staging ("may use") [s01_cisa_aa25_239a, s01_cisa_aa25_239a__chunk_61]
   - recurring large-scale exfiltration ("will likely include") [s01_cisa_aa25_239a, s01_cisa_aa25_239a__chunk_103]
   - the motives for pivoting and for malware cycling ("likely"; "We believe") [s06_talos_weathering_storm, s06_talos_weathering_storm__chunk_05; s08_trend_earth_estries_2023, s08_trend_earth_estries_2023__chunk_03]
   - the common developer ("likely") [s01_cisa_aa25_239a, s01_cisa_aa25_239a__chunk_75]
8. **Future behavior:** Adaptation, expansion of existing-vulnerability use, and TTP evolution are agency assessments hedged "likely" or "expect," not observed fact [s01_cisa_aa25_239a, s01_cisa_aa25_239a__chunk_13; s01_cisa_aa25_239a, s01_cisa_aa25_239a__chunk_12].
9. **Capacity metrics:** No claims on funding, headcount, tooling inventory size, or operational tempo beyond the six RedMike dates.

## Verified Source Receipts

| Claim ID | Category | Hedging | MITRE ID | Prob | Receipts | Verbatim Quotes |
| --- | --- | --- | --- | --- | --- | --- |
| `cap_02` | operational_tradecraft_ttps | `unspecified` | `T1074.002` | 1.00 | `s01_cisa_aa25_239a, s01_cisa_aa25_239a__chunk_61` | [authoring_agency_confirmed] "actors may use as staging areas prior to data exfiltration." |
| `cap_03` | operational_tradecraft_ttps | `likely` | `T1041` | 1.00 | `s01_cisa_aa25_239a, s01_cisa_aa25_239a__chunk_103` | [authoring_agency_confirmed] "An established compromise by these APT actors will likely include recurring, large-scale exfiltration from the compromised netw... |
| `cap_04` | operational_tradecraft_ttps | `confirmed_observed` | `T1190` | 0.82 | `s05_recordedfuture_redmike, s05_recordedfuture_redmike__chunk_14` | [industry_partner_reported] "RedMike’s scanning and exploitation activity occurred on six different occasions from December 2024" |
| `cap_05` | operational_tradecraft_ttps | `likely` | `T1090` | 1.00 | `s06_talos_weathering_storm, s06_talos_weathering_storm__chunk_05`, `s06_talos_weathering_storm, s06_talos_weathering_storm__chunk_05` | [analytic_judgment] "connections from this type of infrastructure are less likely to be flagged as suspicious by network defenders" ; [analytic_judgment] "Th... |
| `cap_06` | operational_tradecraft_ttps | `likely` | `T1070` | 1.00 | `s08_trend_earth_estries_2023, s08_trend_earth_estries_2023__chunk_03` | [industry_partner_reported] "We believe that they do this to reduce the risk of exposure and detection." |
| `cap_09` | infrastructure_resources | `likely` | `T1587.001` | 0.83 | `s01_cisa_aa25_239a, s01_cisa_aa25_239a__chunk_75` | [authoring_agency_confirmed] "The cmd3 and
cmd1 clients were likely written by the same developer since they have similar build path strings and code
structu... |
| `cap_15` | operational_tradecraft_ttps | `likely` | `-` | 1.00 | `s01_cisa_aa25_239a, s01_cisa_aa25_239a__chunk_13`, `s01_cisa_aa25_239a, s01_cisa_aa25_239a__chunk_12`, `s01_cisa_aa25_239a, s01_cisa_aa25_239a__chunk_12` | [authoring_agency_confirmed] "The APT actors will likely continue to adapt their tactics as new vulnerabilities are
discovered and as targets implement mitig... |
