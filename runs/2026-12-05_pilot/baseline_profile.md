# Threat Actor Capability Assessment: Salt Typhoon (aka RedMike, OPERATOR PANDA, UNC5807, Earth Estries, GhostEmperor/FamousSparrow overlaps)

**Scope note.** The sources track overlapping but not identical clusters. CISA and partners state that their reporting only *partially overlaps* with the Salt Typhoon name (naive_c36). ESET treats FamousSparrow and GhostEmperor as distinct groups (naive_c35). Trend Micro says it lacks sufficient evidence that Earth Estries is the same as the Salt Typhoon in recent news (naive_c36). Evidence from Trend, Kaspersky and ESET is therefore treated as adjacent and lower-confidence for Salt Typhoon proper. Claim IDs in brackets refer to the claims array.

## 1. Strategic Intent
The actor is assessed as a PRC state-aligned espionage operator. It targets telecommunications, government, transportation, lodging and military networks worldwide [naive_c1]. The authoring agencies judge that the stolen data can let Chinese intelligence services identify and track targets' communications and movements [naive_c2]. Treasury ties the MSS to Sichuan Juxinhe, which it says was directly involved in the intrusions [naive_c3]. Treasury describes the U.S. telecom compromises as a dramatic escalation against U.S. critical infrastructure [naive_c5]. Recorded Future reads the targeting of lawful intercept programs and U.S. political figures as evidence of strategic intelligence objectives [naive_c4]. Trend reports targeting of a vendor in a telecom supply chain, consistent with a goal of reaching further targets [naive_c6].

## 2. Initial Access & Exploitation
The actor is reported to rely on publicly known (N-day) vulnerabilities in edge devices and not on zero-days [naive_c7, naive_c8]. Cisco IOS XE CVE-2023-20198 and CVE-2023-20273 were exploited in a campaign Recorded Future observed [naive_c9]. Talos, by contrast, found stolen legitimate credentials to be the dominant access path in the incidents it investigated [naive_c10]. The Trend and Kaspersky reporting describes exploitation of public-facing servers (Ivanti, Exchange/ProxyLogon and others) [naive_c11], but that attribution to Salt Typhoon is weaker.

## 3. Operational Tradecraft & LOTL TTPs
The defining feature is living off the land on network devices [naive_c13]. Reported techniques:
- Modifying router configurations and running Guest Shell containers [naive_c12].
- Editing ACLs to permit actor-controlled IPs [naive_c14].
- Redirecting TACACS+ servers [naive_c15].
- Capturing authentication traffic [naive_c16].
- Adding GRE tunnels for persistent access [naive_c19].
- Pivoting from one telecom to another via trusted links [naive_c24].
- Clearing logs [naive_c17].
- Using a custom jump-host capture tool, JumbledPath [naive_c18].
- Persisting for over three years in one case [naive_c20].
- Moving data to China through GRE and MPLS tunnels [naive_c25].

Adjacent Earth Estries and GhostEmperor reporting adds Windows-side LOLBins [naive_c21], heavy DLL sideloading [naive_c22] and the Demodex kernel rootkit [naive_c23].

## 4. Infrastructure & Operational Capacity Tier (RAND OC1-OC5)
The actor uses VPS infrastructure and compromised intermediate routers that are not tied to a known botnet [naive_c26]. It has custom Go-based SFTP clients [naive_c27]. It has shown scale, having attempted exploitation of more than 1,000 Cisco devices in a roughly two-month window [naive_c30]. Talos assesses the actor as well funded [naive_c28]. Trend sees a division of labor with separate infrastructure teams [naive_c29].

**Tier judgment (my analytic judgment; none of the sources use the RAND scale):** the actor sits at the upper end of the scale, approximately OC4-OC5. The basis is sustained multi-year access across multi-vendor carrier infrastructure, custom tooling, a contractor ecosystem and global scale [naive_c31]. This is an inference, not a sourced finding.

## 5. Explicit Evidence Gaps & Unobserved Capabilities
- Initial access vectors remain a critical information gap [naive_c32].
- The origin of the initial credentials is unknown [naive_c33].
- How compromised devices are tasked and how traffic of interest is selected is unknown [naive_c34].
- Vendor naming and attribution disagree [naive_c35, naive_c36].
- Talos could not confirm Salt Typhoon use of several CVEs that CISA and Recorded Future cite [naive_c37].
- The start date differs between sources: Treasury says 2019, CISA says 2021 [naive_c39].
- No disruptive or destructive activity is reported; the operations are espionage-focused [naive_c38].
- Zero-day use is not observed to date [naive_c8].
- The exact exploit used in a related FamousSparrow case was never determined [naive_c40].
- The sources do not document firmware implants or supply-chain tampering at the vendor level. This is an absence of evidence, not evidence of absence.