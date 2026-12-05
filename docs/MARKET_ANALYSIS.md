# DentAgent: market analysis and gap review

*December 2026. Market figures come from web sources (analyst reports, vendor pages, surveys) and are
linked at the end. Several are vendor-published or conflict with each other; those are marked.
Verify any number before using it in a pitch.*

---

## 1. Summary

The dental AI market is real and growing fast, at roughly 20–25% a year. Buyers are already paying for
four things:
- X-ray detection;
- AI scribes and voice charting;
- insurance and revenue-cycle automation;
- AI front-desk receptionists.

**DentAgent's engineering is strong where competitors are weak:**
- every claim is grounded and cited, with measured hallucination and safety rates;
- the agentic workflow pauses for a clinician at each step;
- it runs entirely on the clinic's own hardware.

**It is behind on what buyers actually pay for and what decides a purchase:**
- **no regulatory clearance** for the imaging model;
- **no integration with practice-management software (PMS)**, the top reason clinics drop AI tools;
- **no real-world clinical data** behind the models;
- **no revenue-side features** (insurance, billing, recall that actually sends);
- **no customers or pilots yet.**

---

## 2. The market

### 2.1 Size and growth

| Source | 2026 estimate | Growth |
|---|---|---|
| Grand View Research | ~$1.6 B | 22.7% CAGR to 2033 ($6.6 B) |
| Towards Healthcare | ~$1.47 B | 24.6% CAGR to 2035 |
| Meticulous Research | ~$0.7 B | 25.5% CAGR to 2036 ($6.8 B) |
| Technavio | — | 21% CAGR 2025–30 (+$0.9 B) |
| Narrower segments | workflow platforms ~11%, imaging devices ~12.9%, diagnostic software ~20% | |

Estimates range from $0.5 B to $2 B, depending on how each firm defines the market. Every source agrees on
**~20%+ annual growth**. The broad "AI in dentistry" category grows faster than any single segment.

### 2.2 Adoption and what blocks it

- **43%** of US private-practice dentists use AI for at least one task (ADA Health Policy Institute,
  mid-2026, 552 dentists). Their planned uses centre on **scheduling and charting**, not clinical
  decisions, and the survey found strong scepticism.
- **32%** use at least one AI tool, and another **38%** are considering one (survey of 300 dentists in the
  US, UK and Canada). The top reasons dentists **stopped** using a tool: **cost, poor PMS
  integration, and inaccurate or unreliable results.**
- **51%** of practices want automated insurance verification (Weave 2026 survey).

**Takeaway:** buyers want admin and charting help first, distrust AI that makes clinical decisions,
and drop tools that don't plug into their PMS or that make mistakes.

### 2.3 Competitive landscape

| Segment | Leading players | What they have | Pricing seen |
|---|---|---|---|
| **X-ray detection** | Overjet, Pearl, Videa (VideaHealth), Diagnocat, Denti.AI Detect | FDA 510(k) clearances (one tracker counts Overjet 12, Pearl 8, Videa 4; counts conflict between sources), bitewing/periapical/panoramic X-rays and CBCT, patient-facing overlays for case acceptance | Mostly quote-based; Denti.AI Detect ~$49/location/month |
| **AI scribe & voice charting** | Overjet Voice, Bola AI, Denti.AI Scribe / Voice Perio, DentScribe, Avora, Commure, CareNotes | Ambient notes from the chair-side conversation, **hands-free perio and restorative charting**, referral letters, English and Spanish, PMS write-back | ~$99–$399/location/month (vendor-published, inconsistent) |
| **Revenue cycle** | Overjet (insurance verification, 2025), Videa AutoVerify (2026), Toothy.ai (YC) | Eligibility checks, claims, narratives | Quote-based |
| **Front-desk voice agents** | Weave AI Receptionist, Arini, Patientdesk AI (YC W26, 60+ clinics), XBert | Answer calls, book appointments, verify insurance in real time | ~$99–$249/month |
| **India PMS & AI** | Cliniify (claims 2,200+ clinics), scanO (AI screening), global PMS (Dentrix, Open Dental, CareStack) | Clinic management, AI screening | — |

**Integration is gated by the PMS vendors:**
- **Open Dental** has a public API. Writing to its database is allowed only through that API, and
  it labels vendors that integrate unsafely as "Dangerous/Unknown".
- **Henry Schein One** (Dentrix, Ascend) runs an API Exchange with 140+ authorised vendors, Pearl
  and DentScribe among them.

Being listed in these programmes is effectively a requirement for selling in the US.

### 2.4 Regulation

- **US:** FDA 510(k) is required to market detection or diagnosis on images. The leaders hold several
  clearances each.
- **India:** most sources say CDSCO finalised its Medical Device Software guidance in July 2026 (one
  source still calls it a draft). Under it:
  - **admin AI** (scheduling, billing, CRM) is **not** a medical device;
  - **diagnostic AI on images is** regulated, in classes A–D.
  - The guidance also proposes an Algorithm Change Protocol for updating models without re-licensing.

**Implication:** DentAgent's scheduling, Copilot and documentation features can ship in India without
device approval. Its imaging verdicts can't be marketed as diagnosis until they're cleared.

---

## 3. Where DentAgent is ahead

| Strength | Why it matters | Competitor status |
|---|---|---|
| **Runs on the clinic's own hardware**, with no patient data sent to a cloud | Privacy law (India's DPDP Act, HIPAA), unreliable internet, clinics that don't want data with vendors | No offline/on-premises dental AI product turned up in the research; the leaders are cloud SaaS |
| **Measured grounding: citations on every sentence, 0% invented findings and 0% safety violations on its evals** | "Inaccurate or unreliable results" is a top reason clinics drop AI | Competitors market accuracy for detection; few publish hallucination rates for notes |
| **Agentic, human-in-the-loop workflow** (imaging → SOAP → report, durable pauses, audit trail) | Matches the scepticism: AI drafts, the clinician decides | Most tools are point solutions (scribe or X-ray or phones) |
| **One platform across all four categories** | One vendor instead of four subscriptions | Overjet is the closest to a suite (imaging + voice + RCM) |
| **Open standards and MCP** (FHIR, HL7, DICOM, CSV, an MCP server) | Easier hospital/DSO integration; other AI agents can use it | Uncommon in dental tools |
| **Explainable no-show model** | Shows the drivers; no demographic features | Most reminder tools are rule-based |

---

## 4. What DentAgent is lacking: gap analysis

Ranked by impact on whether a clinic would buy and keep it.

### 🔴 Critical: these block sales

1. **No PMS integration.** This is the #1 reason clinics drop AI tools. DentAgent has its own patient database, so a
   clinic would have to re-enter data or run two systems. There's no Open Dental API integration, no Henry
   Schein One API Exchange listing, and no Cliniify/Indian PMS connector. FHIR/HL7/CSV help with hospitals,
   but dental PMS vendors don't use them for day-to-day data.
2. **No regulatory clearance for imaging.** Competitors hold multiple FDA clearances. DentAgent's vision
   model has a validation protocol but no study and no CDSCO/FDA filing, so its detections can't be sold as
   diagnostic.
3. **Models are built on synthetic data.**
   - The LoRA adapter was trained on generated cases, and its plans are partly templated.
   - The drafting eval has only 16 cases.
   - The vision model has no external clinical validation.
   - "0% hallucination" won't hold up with a buyer until it's shown on real, de-identified notes and a
     larger, independent test set.
4. **No customers, pilots or case studies.** Competitors sell on ROI evidence ("X hours saved per
   week", "Y% more case acceptance"). DentAgent has no usage data or testimonials.

### 🟠 Major: features buyers expect in each category

5. **Imaging scope is narrow.**
   - The detector reads **intraoral photos** (caries, gingivitis, plaque, ulcer…).
   - The market standard is **radiographs**: bitewing, periapical, panoramic, CBCT.
   - Also missing:
     - tooth numbering on images;
     - bone-level and calculus measurement;
     - patient-facing visual overlays for case acceptance, which is how Pearl and Overjet sell.
6. **Voice is dictation, not ambient or structured.**
   - DentAgent transcribes what the dentist dictates.
   - Competitors offer:
     - **ambient scribing** of the dentist–patient conversation;
     - **voice perio charting** (6-point pocket depths called out hands-free), the most widely offered voice feature;
     - restorative charting by voice.
   - English only. India needs Hindi, Kannada, Tamil and other Indian languages, plus code-mixed speech.
7. **No dental charting or treatment planning.** No odontogram, perio chart, treatment plan with CDT
   codes, or plan presentation. SOAP notes alone are only part of a dental record.
8. **No revenue-cycle features.** No insurance eligibility checks, claim drafting, CDT/ICD coding or narratives. This is where
   clinics see ROI directly, and competitors (Overjet, Videa, Toothy) are moving in. In India the
   equivalent is billing, GST invoicing, packages and EMI tracking.
9. **Reminders don't actually reach patients.** No-show risk is scored and reminders are drafted,
   but there's no SMS, **WhatsApp** (essential in India) or email sending, no phone voice agent, and
   no two-way confirmation.

### 🟡 Important: needed to scale beyond one clinic

10. **Production infrastructure:**
    - SQLite on one machine;
    - no automated backups or replication;
    - no multi-location/DSO dashboards;
    - no high availability.
11. **Compliance paperwork:** no HIPAA documentation or BAA template, no SOC 2, no DPDP Act data-processing
    terms, no penetration test. Encryption and roles exist in code; buyers want audits.
12. **Model ceiling:**
    - The base model has 1.7B parameters. *Update (Dec 2026):* the Copilot now has its own tool-calling
      adapter (18/18 with thinking off, against 9/18 for the base model).
    - *Update:* the adapters now run on llama.cpp on the CPU (4-bit base, ~5 s per SOAP draft, 9–14 s per
      Copilot question), so a clinic PC without a GPU works; Copilot latency is still higher than on a GPU.
    - The adapters were trained mostly on generated cases; real clinician edits are now captured for retraining.
13. **Clinic-facing product polish:**
    - a single-page web UI, with no tablet or mobile app for chair-side use;
    - no onboarding, no in-app analytics (time saved, notes drafted, no-shows prevented).
14. **No business model:** no pricing, packaging or licensing (perpetual vs. per seat), and no support or update plan
    for on-premises installs. Installing and updating software in each clinic is harder than cloud SaaS.

---

## 5. Positioning recommendation

**Don't fight Overjet and Pearl on X-ray detection.** They have years of clearances and data. Compete where
DentAgent's design wins:

> **A private, all-in-one AI assistant for the clinic: voice notes, charting, patient communication and
> scheduling, where every AI statement is cited and approved by the dentist, and patient data never leaves
> the clinic.**

**Beachhead market:** independent clinics and small chains in **India** (and similar markets: the Middle East,
Southeast Asia). Why:
- Cloud US competitors are weakest there: they focus on US insurance, use English only, and have high prices.
- The DPDP Act raises the value of keeping data on-site.
- Admin and documentation AI needs no CDSCO device licence.
- WhatsApp and multilingual voice are unmet needs.

---

## 6. Prioritised roadmap to close the gaps

| # | Action | Closes gap | Effort |
|---|---|---|---|
| 1 | **WhatsApp + SMS sending** for approved reminders and recalls, with two-way confirm/reschedule | 9 | Small |
| 2 | **PMS connector for one target PMS**: Cliniify or another Indian PMS (India), or the Open Dental API (US). Read patients and appointments, write notes back | 1 | Medium |
| 3 | **Pilot with 2–3 clinics**, measuring minutes saved per note, edit rate on drafts and no-shows prevented; collect consented, de-identified notes | 3, 4 | Medium |
| 4 | **Retrain the LoRA on real de-identified notes**; grow the eval set to 200+ cases with clinician-written references; publish the numbers | 3 | Medium |
| 5 | **Voice perio charting + ambient mode**; Hindi/Kannada support (Whisper is multilingual) | 6 | Medium |
| 6 | **Odontogram + treatment plan** with codes, fed by the SOAP note and imaging | 7 | Medium |
| 7 | **Billing (India)**: invoices, GST, packages; later US insurance eligibility | 8 | Medium |
| 8 | **Radiograph model** (bitewing/periapical) + validation study → CDSCO filing | 2, 5 | Large |
| 9 | **Packaging**: installer, auto-update, backups, Postgres option, pricing (e.g. per-clinic annual licence) | 10, 14 | Medium |
| 10 | **Compliance pack**: DPDP processing terms, HIPAA docs, security review | 11 | Medium |
| 11 | **Tablet chair-side UI + ROI dashboard** | 13 | Medium |

**Fastest path to a first paying clinic:** items 1 → 2 → 3. Messaging that actually reaches patients, data
that lives in the clinic's existing PMS, and real usage numbers address the three biggest adoption
barriers (integration, value, trust) with the least new AI work.

---

## Sources

- Market size: [Grand View Research](https://www.grandviewresearch.com/industry-analysis/ai-dentistry-market-report), [Meticulous Research](https://www.meticulousresearch.com/product/ai-in-dentistry-market-7118), [Towards Healthcare](https://www.towardshealthcare.com/insights/dental-ai-screening-market-sizing), [Technavio](https://www.technavio.com/report/ai-in-dentistry-market-industry-analysis), [SNS Insider](https://www.snsinsider.com/reports/ai-in-dentistry-market-11731), [The Business Research Company: workflow platforms](https://www.thebusinessresearchcompany.com/report/artificial-intelligence-ai-powered-dental-workflow-platforms-market-report)
- Adoption: [ADA Health Policy Institute: dentists' AI usage and attitudes](https://www.ada.org/resources/research/health-policy-institute/dental-practice-research/dentists-ai-usage-and-attitudes), [Becker's Dental: 32% of dentists using AI](https://www.beckersdental.com/?p=24450), [Weave AI receptionist & insurance automation](https://thehealthcaretechnologyreport.com/weave-expands-ai-receptionist-and-insurance-automation-for-healthcare-practices/)
- Imaging competitors and FDA: [FDA-cleared dental AI tracker](https://dentalaitools.com/fda-cleared-dental-ai), [Overjet vs Pearl (Overjet blog)](https://www.overjet.com/blog/overjet-vs-pearl-dental-ai-software), [Dental AI buyer's guide](https://tacavar.com/blog/dental-ai-buyers-guide-pearl-overjet-videahealth/)
- Scribes and voice: [DeepCura: best AI scribe for dentists](https://www.deepcura.com/resources/best-ai-scribe-for-dentists), [Denti.AI rankings](https://www.denti.ai/blog-posts/best-dental-ai-software), [CareNotes comparison](https://www.carenotes.ai/carenotes-vs-competitors/), [Commure comparison](https://www.commure.com/blog-scribe/best-ai-scribe-for-dentistry)
- Front desk and revenue cycle: [Patientdesk AI pre-seed](https://theaiinsider.tech/2026/02/25/patientdesk-ai-raises-1m-pre-seed-backed-by-y-combinator-to-modernize-dental-front-desks/), [Toothy.ai (YC)](https://www.ycombinator.com/companies/toothy-ai), [Videa AutoVerify](https://videa.ai/news/videahealth-launches-autoverify-to-bring-speed-and-accuracy-to-insurance-eligibility-checks), [Overjet insurance verification](https://www.healthcaredive.com/press-release/20250603-overjet-launches-ai-powered-dental-insurance-verification), [Keragon: AI dental receptionist](https://www.keragon.com/blog/ai-dental-receptionist)
- PMS integration: [Open Dental third-party vendors](https://opendental.com/site/vendorsthirdparty.html), [Open Dental integration types](https://opendental.com/site/integrationtypes.html), [Henry Schein One API Exchange](https://www.henryscheinone.com/dental-solutions/api-exchange/api-exchange-practices/), [DentScribe joins HS1 Exchange](https://www.dentistrytoday.com/dentscribe-joins-henry-schein-one-exchange/)
- India and regulation: [CDSCO software-as-medical-device guide (Surgy)](https://surgy.health/blog/cdsco-software-as-medical-device-india), [CDSCO medical device software guidance (Pubrica)](https://pubrica.com/insights/india-cdsco-medical-device-software-guidance-2026/), [Top dental software companies 2026 (scanO)](https://scanoai.com/blog/top-dental-software-companies-in-2026-global-indian-leaders), [Cliniify](https://cliniify.com/)
