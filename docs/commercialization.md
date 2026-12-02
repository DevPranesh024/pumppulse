# Commercialization plan

All figures below are **assumptions for planning**, not market research. They are stated so evaluators can see the reasoning.
Replace them with numbers from real conversations with customers (e.g. your own university's estate office) where you can.
Cite any external market figures you add in the report.

## 1. Problem and value proposition

Water pumps in hostels, apartments, hospitals and small factories are usually maintained **reactively**: a problem is
noticed only after the pump fails, causing water outages, emergency call-out charges and sometimes motor burn-out.
Sound changes (bearing wear, cavitation, imbalance, leakage) often appear before failure, but nobody listens to every pump every day.

**PumpPulse:** record 10 seconds of pump sound → a deep learning model flags abnormal behaviour → the maintenance team
gets an alert and a history per pump. No sensors wired into the pump, no expert needed to interpret vibration charts.

**Why deep learning, not rules:** abnormal pump sounds differ in subtle frequency patterns that vary by pump and are
buried in background noise (the MIMII recordings include real factory noise). A fixed rule such as "loudness above X dB" cannot
separate these; a CNN learns the patterns from labelled spectrograms.

## 2. Target customers

| Segment | Typical pumps | Pain point | Buyer |
|---|---|---|---|
| University hostels | Several per campus | Water outages affect hundreds of students | Estate / facilities office |
| Apartment associations | 2–6 (sump, overhead, borewell) | Outages, costly emergency repairs | Association committee |
| Hospitals | Many, critical | Water is safety-critical | Facility manager |
| Small industries | Process and utility pumps | Unplanned downtime | Plant maintenance head |
| Facility management companies | Many sites | Need proof of maintenance for clients | Operations manager |

**First customer:** pilot at our own university's hostels (free, 2–3 months) to collect real recordings, measure
usefulness, and get a testimonial.

## 3. Competition and differentiation

- **Manual inspection / AMC contracts:** periodic, not continuous; depends on technician skill.
- **Industrial vibration-monitoring systems:** accurate but need mounted sensors, installation and higher cost; aimed at large plants.
- **PumpPulse:** works from a phone or low-cost microphone, browser-based, priced for small sites, and keeps a per-pump history.

## 4. Business model: simple subscription (SaaS)

| Plan | Pumps | Features | Price (assumption) |
|---|---|---|---|
| Free trial | 1 pump, 30 days | Upload & analyse, history | ₹0 |
| Starter | up to 3 | Unlimited analyses, alerts, history | ₹499 / month |
| Standard | up to 10 | + dashboard for multiple users, monthly PDF report | ₹1,499 / month |
| Facility | up to 40 | + multiple sites, priority support | ₹4,999 / month |

Annual billing: 2 months free. Optional add-on later: a pre-configured recording kit (microphone + small computer) for
automatic daily recordings, sold at cost plus margin.

**Pricing logic (assumption):** a single emergency pump repair or motor rewind visit typically costs a site far more than a few
months of Starter, so the subscription only has to prevent one serious failure per year to pay for itself. Validate this with pilot customers.

## 5. Costs (assumptions, monthly unless noted)

**Development (one-time):** built by the 3-member team as a course project; tools are free (Colab, VS Code, open-source libraries).

| Operating item | Prototype | First 50 customers (assumption) |
|---|---|---|
| Backend hosting (CPU container) | ₹0 (free tier) | ~₹1,500–3,000 (small paid instance + persistent disk) |
| Frontend hosting | ₹0 | ₹0–1,700 |
| Database & recording storage | ₹0 (SQLite) | ~₹500–1,500 (managed Postgres + object storage) |
| Domain name | — | ~₹100 (≈₹1,000/year) |
| Model retraining (Colab / GPU hours) | ₹0 | ~₹1,000 |
| Support & maintenance (part-time) | team | the main real cost: founders' time |

Inference is cheap: the CNN runs on CPU in milliseconds per clip (measure and report the real `processing_ms`), so serving cost
grows slowly with users. Check current provider prices before finalising these numbers.

**Break-even illustration:** if operating costs are about ₹8,000/month (top of the ranges above) and the average customer pays
₹1,000/month, about 8 paying customers cover hosting; salaries need many more. Present this as an illustration, not a forecast.

## 6. Go-to-market

1. **Pilot (months 0–3):** own campus hostels; free; collect real pump recordings with technician-confirmed labels.
2. **Validate:** compare alerts against actual maintenance findings; retrain with local data.
3. **Launch (months 4–9):** apartment associations and nearby hostels via direct visits and facility-manager networks; free trial → Starter.
4. **Grow (year 2):** facility management companies (one contract = many sites); recording kit; regional language UI.

## 7. Customer benefits

- Earlier warning, fewer sudden water outages
- Lower emergency repair cost; planned maintenance instead
- A record of every check per pump (useful for audits and AMC disputes)
- No special sensors or expertise needed

## 8. Risks and ethics

- **Accuracy on new pumps:** the model was trained on MIMII (4 industrial pump models). It must be validated and fine-tuned on
  customers' pumps before claims are made. PumpPulse supports, not replaces, technician judgement.
- **False alarms / missed faults:** show probabilities, let users mark alerts as inspected, and track outcomes to improve.
- **Privacy:** recordings may capture speech nearby; record only in pump rooms, keep clips short, store only what is needed.
- **Dataset licence:** MIMII is CC BY-SA 4.0. Cite it and respect share-alike terms for derived data.

## 9. Future improvements

- Mobile app that records directly in the browser/phone
- Scheduled automatic recordings from a fixed low-cost microphone
- Fine-tuning per site with a few labelled local recordings; unsupervised (autoencoder) mode for pumps without fault examples
- Fault-type classification (e.g. bearing vs cavitation) once labelled data exists
- SMS/WhatsApp/email alert notifications; multi-user teams and roles

---

# Business Model Canvas (one page)

| Key Partners | Key Activities | Value Proposition | Customer Relationships | Customer Segments |
|---|---|---|---|---|
| Pump service / AMC technicians · Facility management firms · University estate offices (pilot) · Cloud hosting providers · MIMII dataset (Hitachi) | Model training & improvement · App development & hosting · Pilot deployments · Customer support | Early warning of pump faults from a 10-second sound recording · No sensors or experts needed · Per-pump history & maintenance alerts · Affordable for small sites | Self-service web app · Free trial · Onboarding call for larger sites · Monthly health report | University hostels · Apartment associations · Hospitals · Small industries · Facility management companies |
| | **Key Resources** | | **Channels** | |
| | Trained CNN model & data pipeline · Web platform · Team ML/software skills · Labelled pump recordings (growing) | | Direct visits & demos · Facility-manager networks · Partner technicians · Website | |

| Cost Structure | Revenue Streams |
|---|---|
| Cloud hosting & storage · Development & support time · Model retraining compute · Sales/pilot travel | Monthly/annual subscriptions per number of pumps (Starter / Standard / Facility) · Optional recording kit sales · Enterprise contracts for FM companies |
