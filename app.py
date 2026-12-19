import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from flask import Flask, render_template, request, jsonify

# Download required NLTK resources (runs once)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

app = Flask(__name__)

# Complete Web-Researched Knowledge Base for Ray-Ban Meta Glasses (Gen 3)
FAQS = [
    # --- OVERVIEW & LAUNCH ---
    {
        "category": "Overview",
        "question": "When were the Ray-Ban Meta Gen 3 glasses released?",
        "tags": "launch release date announced meta connect 2026 available buy india us september october",
        "answer": "Ray-Ban Meta (Gen 3) was announced at Meta Connect on September 23, 2026. Global sales began on September 24, 2026, and India retail availability rolled out between September 24 and October 1, 2026 across 27 color and lens combinations."
    },
    {
        "category": "Pricing",
        "question": "What is the price of Ray-Ban Meta Gen 3 glasses in India and the US?",
        "tags": "cost price rs rupees inr usd dollar how much polarized transitions gst tax",
        "answer": "In India, Ray-Ban Meta Gen 3 starts at ₹44,300 (GST included) for standard configurations—₹4,400 more than Gen 2's ₹39,900 launch price. In the US, pricing starts at $449 USD (before sales tax), which is $70 more than Gen 2 ($379). Upgraded lenses such as Transitions® or prescription lenses cost extra."
    },
    {
        "category": "Pricing",
        "question": "Where can I buy genuine Ray-Ban Meta Gen 3 glasses in India?",
        "tags": "buy store retailer authentic official warranty india rayban.com lawrence mayo r kumar",
        "answer": "In India, you can purchase genuine pairs backed by the official brand warranty directly from Ray-Ban.com and authorized optical retailers including Lawrence & Mayo and R. Kumar Opticians."
    },
    {
        "category": "Pricing",
        "question": "Is a monthly subscription required to use Ray-Ban Meta Gen 3?",
        "tags": "subscription fee monthly cost free paywall membership plan",
        "answer": "No subscription or monthly fee is required. Core features—including the 12 MP camera, open-ear audio, phone calls, and Meta AI—are included with your purchase."
    },
    {
        "category": "Warranty",
        "question": "What warranty comes with Ray-Ban Meta Gen 3?",
        "tags": "warranty guarantee defects repair essilorluxottica 12 months 1 year",
        "answer": "Ray-Ban Meta Gen 3 comes with a 12-month warranty against manufacturing defects provided by EssilorLuxottica."
    },

    # --- DESIGN, WEIGHT & FIT ---
    {
        "category": "Design & Frames",
        "question": "What frame styles are available for Gen 3?",
        "tags": "frames styles models wayfarer aviator zena cat eye colors shape combinations",
        "answer": "Gen 3 is available in three core frame styles across 27 color and lens combinations: Wayfarer (classic square), Aviator (teardrop—new to the smart glasses lineup), and Zena (a slimmer cat-eye shape)."
    },
    {
        "category": "Design & Frames",
        "question": "How much do Ray-Ban Meta Gen 3 glasses weigh?",
        "tags": "weight grams heavy light standard large charging case",
        "answer": "For the Wayfarer Gen 3, the glasses weigh 51.5 g in Standard size and 53.8 g in Large size. The charging case weighs 133 g."
    },
    {
        "category": "Design & Frames",
        "question": "What sizes and dimensions are available?",
        "tags": "size standard large hinge to hinge mm width 129mm 135mm fit dimensions",
        "answer": "Gen 3 comes in Standard and Large sizes. For the Wayfarer, hinge-to-hinge width is 129 mm (Standard) and 135 mm (Large), with slimmer frames and a 149 mm temple length."
    },
    {
        "category": "Design & Frames",
        "question": "Are the frames comfortable and adjustable?",
        "tags": "comfort adjust temple tips overextension hinges bend optician slipping loose fit",
        "answer": "Yes. Gen 3 introduces slimmer, lighter frames with over-extension hinges that flex past 90 degrees for durability, plus adjustable temple tips that an optician can bend for a custom, secure fit."
    },
    {
        "category": "Design & Frames",
        "question": "What is the Aviator Connect Limited Edition?",
        "tags": "limited edition aviator 90th anniversary 579 special",
        "answer": "The Aviator Connect Limited Edition is a special release marking the Aviator frame's 90th anniversary, priced at $579 USD and sold for a limited time through select channels."
    },

    # --- LENSES & PRESCRIPTION ---
    {
        "category": "Lenses & Rx",
        "question": "Do Ray-Ban Meta Gen 3 glasses support prescription lenses?",
        "tags": "prescription rx power glasses eyesight minus plus diopter",
        "answer": "Yes, Gen 3 is prescription-ready and supports lenses from -12.00 to +6.00 total power across eligible configurations."
    },
    {
        "category": "Lenses & Rx",
        "question": "What lens options are available?",
        "tags": "transitions polarized tinted clear green brown gradient sun blue light",
        "answer": "Available lens options include Clear, Sun (tinted/gradient), Polarized, and Transitions® photochromic lenses, depending on the frame style and colorway."
    },

    # --- CAMERA & VIDEO ---
    {
        "category": "Camera & Video",
        "question": "What are the camera and video specifications?",
        "tags": "camera mp megapixel video 3k 1080p 720p fps resolution 3024 4032 photo hyperlapse slow motion",
        "answer": "They feature a 12 MP ultra-wide camera (3024 × 4032 px photos) housed in a 36% smaller camera/LED opening than Gen 2. Video records up to 3K Ultra HD at 30 fps, 1080p+ at 30/60 fps, or 720p+ at 120 fps, with support for Dynamic Photos, hyperlapse, and slow motion."
    },
    {
        "category": "Camera & Video",
        "question": "Did the camera improve from Gen 2 to Gen 3?",
        "tags": "camera upgrade same unchanged gen 2 gen 3 cutout smaller",
        "answer": "The camera sensor and video modes are unchanged from Gen 2 (12 MP ultra-wide, 3K 30 fps). However, the physical camera and LED cutout on the front of the frame is 36% smaller and more discreet on Gen 3."
    },
    {
        "category": "Camera & Video",
        "question": "Can I livestream directly from Ray-Ban Meta Gen 3 glasses?",
        "tags": "live stream streaming instagram facebook broadcast pov",
        "answer": "Yes, you can livestream hands-free directly to Instagram Live and Facebook Live, with viewer comments read aloud through the open-ear speakers."
    },
    {
        "category": "Camera & Video",
        "question": "How do photos and videos sync to my phone?",
        "tags": "transfer import sync wifi meta ai app gallery automatic download",
        "answer": "When you place the glasses inside the charging case while connected to Wi-Fi, captured photos and videos automatically sync to the Meta AI app on your smartphone."
    },

    # --- AUDIO & MICROPHONES ---
    {
        "category": "Audio & Calls",
        "question": "How many microphones do the Gen 3 glasses have?",
        "tags": "mic microphone 6 array noise reduction background wind calls voice",
        "answer": "Gen 3 upgrades to a 6-microphone array (up from 5 on Gen 2), engineered to cut more than 90% of background noise during phone calls and voice commands."
    },
    {
        "category": "Audio & Calls",
        "question": "What kind of speakers do they have?",
        "tags": "speakers open ear audio adaptive volume music spotify podcasts leak sound",
        "answer": "They feature dual open-ear speakers with adaptive volume so you can listen to music, podcasts, and calls while staying aware of your surroundings. Note that open-ear speakers can leak some sound at high volume and don't block out loud traffic like sealed earbuds."
    },
    {
        "category": "Audio & Calls",
        "question": "Does Ray-Ban Meta Gen 3 support Dolby Atmos or spatial audio?",
        "tags": "dolby atmos spatial audio 3d sound update release",
        "answer": "At launch on September 23, 2026, Meta stated that Dolby Atmos spatial-audio video capture would arrive via a future software update, though it is not yet listed as live on the official Gen 3 spec sheet."
    },

    # --- BATTERY & CHARGING ---
    {
        "category": "Battery & Charging",
        "question": "How long does the battery last on a single charge?",
        "tags": "battery life hours charge duration how long 9 hours 50 case",
        "answer": "Gen 3 is rated for up to 9 hours of mixed-use battery life on a single charge (1 hour more than Gen 2). The charging case provides up to 50 additional hours of charge (up from 48 hours on Gen 2)."
    },
    {
        "category": "Battery & Charging",
        "question": "How fast do the glasses and charging case charge?",
        "tags": "fast charge charging time 50 percent 20 minutes usb c case",
        "answer": "The glasses fast-charge to 50% in about 20 minutes inside the charging case. The case recharges via USB-C."
    },

    # --- CONTROLS, AI & TRANSLATION ---
    {
        "category": "Controls & AI",
        "question": "What is the new configurable action button?",
        "tags": "action button customizable shortcut press control meta ai capture message",
        "answer": "Gen 3 adds a dedicated, customizable action button alongside the capture button and temple touch controls. You can map it to summon Meta AI directly, start a capture, or send a message with one press."
    },
    {
        "category": "Controls & AI",
        "question": "Does Ray-Ban Meta Gen 3 support live translation?",
        "tags": "translate translation languages 20 live audio",
        "answer": "Yes, according to Meta's FAQ, the glasses support live translation across 20 languages using Meta AI."
    },
    {
        "category": "Controls & AI",
        "question": "What else can Meta AI do on the glasses?",
        "tags": "meta ai assistant hey meta multimodal reminders voice messages description",
        "answer": "Meta AI provides hands-free voice assistance, multimodal visual Q&A (looking at what you see), live translation, voice messaging, music playback control, and spoken descriptions of your surroundings."
    },

    # --- STORAGE, CONNECTIVITY & COMPATIBILITY ---
    {
        "category": "Storage & Connectivity",
        "question": "How much storage do Ray-Ban Meta Gen 3 glasses have?",
        "tags": "storage memory gb 32gb photos videos capacity space 1000 100",
        "answer": "They include 32 GB of built-in flash storage, rated by Meta to hold over 1,000 photos or more than 100 30-second videos."
    },
    {
        "category": "Storage & Connectivity",
        "question": "What phones and OS versions are compatible?",
        "tags": "compatibility iphone android ios 17 10 bluetooth 5.3 wifi 6 phone app",
        "answer": "Gen 3 connects via Bluetooth 5.3 and Wi-Fi 6 and requires a smartphone running iOS 17+ or Android 10+ with the Meta AI app installed."
    },
    {
        "category": "Storage & Connectivity",
        "question": "Can I use the glasses without my phone nearby?",
        "tags": "standalone offline without phone internet connected",
        "answer": "You can capture photos and videos standalone into the 32 GB internal storage, but live translation, music streaming, phone calls, and Meta AI require your paired smartphone to be nearby and connected."
    },

    # --- DISPLAY, PRIVACY & DURABILITY ---
    {
        "category": "Display & Privacy",
        "question": "Do Ray-Ban Meta Gen 3 glasses have a built-in display or AR screen?",
        "tags": "screen display ar hud lens visual neural band 799",
        "answer": "No. Gen 3 has no in-lens screen—you interact through voice, touch controls, the action button, and open-ear speakers. If you want an in-lens display with the Meta Neural Band, that is the separate Meta Ray-Ban Display model starting at $799."
    },
    {
        "category": "Display & Privacy",
        "question": "How does the privacy capture LED work?",
        "tags": "privacy led light indicator cover camera spying recording warning",
        "answer": "A built-in capture LED lights up whenever you take a photo or record video so people nearby are aware. If the LED is blocked or covered, the camera will not capture until it is cleared."
    },
    {
        "category": "Durability & Care",
        "question": "Are Ray-Ban Meta Gen 3 glasses water resistant?",
        "tags": "waterproof water resistant rain sweat ipx4 splash swimming submersion",
        "answer": "Yes, they carry an IPX4 water-resistance rating, protecting against light splashes and sweat. They are not designed for swimming or submersion."
    },

    # --- COMPARISONS & OTHER 2026 MODELS ---
    {
        "category": "Comparisons",
        "question": "What is the difference between Ray-Ban Meta Gen 3 and Gen 2?",
        "tags": "gen 2 vs gen 3 compare upgrade difference better changes 8 hours 9 hours",
        "answer": "Compared to Gen 2, Gen 3 adds: (1) 9-hour battery vs. 8 hours (and 50 vs. 48 extra hours from the case), (2) a 6-mic array vs. 5 mics, (3) a 36% smaller camera/LED cutout, (4) a customizable action button, (5) slimmer frames with over-extension hinges and adjustable temple tips, and (6) new Aviator and Zena frame shapes. The 12 MP camera, 3K video modes, and 32 GB storage are unchanged."
    },
    {
        "category": "Comparisons",
        "question": "What is the difference between Ray-Ban Meta Gen 3 and Ray-Ban Meta Audio?",
        "tags": "ray ban meta audio 349 camera free 43g 12 hours compare",
        "answer": "Ray-Ban Meta Audio ($349 USD) has NO camera, weighs only 43 grams (the lightest Meta AI glasses), and offers up to 12 hours of battery life (plus 48 hours from the case). Gen 3 ($449 USD) includes the 12 MP / 3K camera, 9-hour battery, and action button."
    },
    {
        "category": "Comparisons",
        "question": "What is the Meta Adventurer ($249)?",
        "tags": "meta adventurer 249 cheapest budget affordable plug in case",
        "answer": "The Meta Adventurer in Black ($249 USD, on sale October 23, 2026) is Meta's most affordable AI glasses model, featuring grey lenses and a plug-in charging case."
    },
    {
        "category": "Comparisons",
        "question": "What is the difference between Gen 3 and Meta Ray-Ban Display?",
        "tags": "meta ray ban display 799 neural band screen hud compare",
        "answer": "Meta Ray-Ban Display (from $799 USD) includes an in-lens display and comes with the Meta Neural Band wristband controller. Ray-Ban Meta Gen 3 ($449 USD / ₹44,300) has no display and focuses on lighter everyday eyewear with audio, camera, and voice/button AI controls."
    },
    {
        "category": "Comparisons",
        "question": "Should I upgrade from Gen 2 to Gen 3?",
        "tags": "worth it upgrade buy gen 2 or gen 3 advice",
        "answer": "Gen 3 is the best pick if you're a first-time buyer, upgrading from Gen 1, take frequent calls in noisy places (6-mic array), want the new Aviator/Zena frames, or want the customizable action button. If you already own Gen 2 and are happy with its battery and fit, the camera and core AI experience remain the same."
    }
]

# NLP Preprocessing Pipeline
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    tokens = nltk.word_tokenize(text)
    cleaned = [
        lemmatizer.lemmatize(tok)
        for tok in tokens
        if tok.isalnum() and tok not in stop_words
    ]
    return " ".join(cleaned)

# Build searchable corpus (Question weighted heavily + Tags + Category)
corpus = [
    preprocess_text(f"{f['question']} {f['question']} {f['tags']} {f['category']}")
    for f in FAQS
]

vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
tfidf_matrix = vectorizer.fit_transform(corpus)

def match_faq(query: str, threshold: float = 0.14):
    cleaned = preprocess_text(query)
    if not cleaned.strip():
        return {
            "answer": "I didn't catch enough detail to match that. Try asking about Ray-Ban Meta Gen 3 price, weight, battery life, camera specs, frames, or differences from Gen 2.",
            "category": "Help",
            "matched_question": None,
            "confidence": 0.0,
            "suggestions": [FAQS[1]["question"], FAQS[19]["question"], FAQS[30]["question"]]
        }

    q_vec = vectorizer.transform([cleaned])
    scores = cosine_similarity(q_vec, tfidf_matrix).flatten()
    ranked_indices = scores.argsort()[::-1]

    best_idx = ranked_indices[0]
    best_score = float(scores[best_idx])

    suggestions = [FAQS[i]["question"] for i in ranked_indices[1:3] if scores[i] > 0.05]
    if not suggestions:
        suggestions = [FAQS[1]["question"], FAQS[12]["question"]]

    if best_score < threshold:
        return {
            "answer": (
                "I couldn't find an exact match for that in my Gen 3 knowledge base. "
                "Here are a few topics I know well—tap any button below or try rephrasing your question."
            ),
            "category": "Fallback",
            "matched_question": None,
            "confidence": round(best_score, 2),
            "suggestions": [FAQS[0]["question"], FAQS[12]["question"], FAQS[30]["question"]]
        }

    best_faq = FAQS[best_idx]
    return {
        "answer": best_faq["answer"],
        "category": best_faq["category"],
        "matched_question": best_faq["question"],
        "confidence": round(min(best_score * 1.35, 0.99), 2),
        "suggestions": suggestions
    }

@app.route("/")
def index():
    categories = sorted(list({f["category"] for f in FAQS}))
    return render_template("index.html", categories=categories, faqs=FAQS)

@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    user_message = data.get("message", "").strip()
    if not user_message:
        return jsonify({"error": "Empty message"}), 400
    return jsonify(match_faq(user_message))

if __name__ == "__main__":
    app.run(debug=True, port=5000)