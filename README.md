# Urmila Sri Chakra Goud Code Alpha Task-2 Chatbot Using NLP Libraries
# Ray-Ban® Meta Gen 3 — AI FAQ Concierge

A web-based NLP FAQ chatbot built with **Python (Flask)**, **NLTK**, and **Scikit-Learn**, styled after the official **Ray-Ban.com** storefront. It answers **35 comprehensive questions** about the Ray-Ban Meta Glasses (Gen 3)—covering specs, pricing (India & US), frame styles, weight, camera, battery life, live translation, privacy LED, warranty, and comparisons with Gen 2 and other 2026 Meta AI glasses.

---

## Features

* **NLP Preprocessing Pipeline (NLTK):** Automatically lowercases input, removes punctuation and stopwords, tokenizes, and lemmatizes words (`WordNetLemmatizer`).
* **Hybrid Intent Matching (Scikit-Learn):** Uses `TfidfVectorizer` (unigrams & bigrams with sublinear TF scaling) and **Cosine Similarity** across weighted questions, keyword tags, and categories.
* **35 Verified FAQs:** Includes launch dates, India (`₹44,300` GST-inclusive) & US (`$449`) pricing, frame weights (`51.5 g` / `53.8 g`), 12 MP / 3K camera specs, 9-hour battery, 6-mic array, 20-language live translation, Aviator Connect Limited Edition, Ray-Ban Meta Audio, Meta Adventurer, and Meta Ray-Ban Display comparisons.
* **Authentic Ray-Ban UI:** Clean high-contrast storefront design featuring the official Ray-Ban script logo, pure white/jet-black/`#EA302B` Laser Red palette, live product photo switching (*Wayfarer*, *Aviator*, *Zena*), typing indicator, match confidence badges, and clickable follow-up prompts.

---

## 📁 Project Structure

```text
rayban_faq_bot/
├── app.py
├── README.md
├── static/
│   └── images/
│       ├── logo.png
│       ├── wayfarer.png
│       ├── aviator.png
│       └── zena.png
└── templates/
    └── index.html
