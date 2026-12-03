# Part 1: Problem statement

## 1.1 Problem
Companies launching a product need to know what creators and customers are saying about it. Today they use social-listening tools (for example Brandwatch, Brand24) and manually read reviews on selling sites (Amazon, Flipkart), social media, and creator videos. `[YOU]`

## 1.2 Pain points `[YOU]`
1. **Information overload:** a single product can have hundreds of videos and thousands of comments.
2. **Manual analysis:** reading and summarizing takes too much time.
3. **Raw output:** some tools return raw mentions that are hard to turn into decisions.

## 1.3 Users
- **Primary user:** product or marketing manager `[YOU]`
- **Secondary users:** product designers and other teams whose job is to grow and improve a product `[YOU]`

## 1.4 What the user decides with this
- Which problems to fix or respond to early (for example repeated quality complaints, a fake-product rumor) `[YOU]`
- Whether the launch is being received well overall `[YOU]`

## 1.5 Solution in one sentence
Product Launch Radar searches YouTube for a product, reads creator transcripts and viewer comments (English and Hindi), and sends the company a structured summary of opinions, feedback, and early warnings for 28 days after launch. `[YOU, refined]`

## 1.6 Scope

**In scope for v1**
- YouTube as the only source
- English and Hindi transcripts and comments
- Automatic discovery of what people discuss (aspects) per product
- 28-day monitoring with weekly email reports and instant alert emails
- Simple read-only dashboard, refreshed on schedule

**Out of scope for v1** (moved to the v2 backlog)
1. Instagram, Facebook, and other platforms without API access `[YOU]`
2. Reddit, Amazon, Flipkart reviews `[YOU, Q6]`
3. User accounts and login `[YOU, Q6]`
4. Competitor comparison `[YOU, Q6]`
5. Chat with the data (RAG) `[YOU, Q6]`
6. Real-time (live) updates. Data refreshes on a schedule only `[DRAFT]`
7. Languages other than English and Hindi `[DRAFT]`

## 1.7 Success criteria `[YOU, Q7]`
1. A first run analyzes up to 50 videos plus their comments in **under 10 minutes**, and later runs finish in **under 3 minutes**.
2. Sentiment is correct on **at least 80%** of 100 hand-labelled comments (D1).
3. Reports for two different product types (a phone and a car) both work without changing the code.
