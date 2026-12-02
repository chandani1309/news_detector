import re
from dataclasses import dataclass, field
from typing import List, Literal, Optional
import numpy as np
import requests
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

# --- Page Config ---
st.set_page_config(page_title="AI Fake News Detector", page_icon="🔍", layout="centered")

# --- 1. Curated Fact Database ---
FACT_DB = [
    {
        "id": "FC-001",
        "claim": "Drinking boiled neem water cures all types of viral fevers within 24 hours.",
        "verdict": "false",
        "explanation": "No clinical evidence shows neem water cures all viral fevers within 24 hours; medical evaluation is required for persistent fever.",
    },
    {
        "id": "FC-002",
        "claim": "The Reserve Bank of India is the central banking institution of India.",
        "verdict": "true",
        "explanation": "Established under the RBI Act, 1934, the Reserve Bank of India serves as India's central bank and regulates monetary policy.",
    },
    {
        "id": "FC-003",
        "claim": "Eating raw garlic completely prevents COVID-19 infection.",
        "verdict": "false",
        "explanation": "Health agencies note there is no scientific evidence that eating raw garlic prevents COVID-19 infection.",
    },
    {
        "id": "FC-004",
        "claim": "Solar photovoltaic panels convert sunlight directly into electricity.",
        "verdict": "true",
        "explanation": "Photovoltaic cells generate direct current electricity when exposed to light via the photovoltaic effect.",
    },
    {
        "id": "FC-005",
        "claim": "Drinking hot lemon water kills coronavirus in the throat immediately.",
        "verdict": "false",
        "explanation": "Warm liquids can soothe a throat, but drinking lemon water does not eliminate coronavirus infection.",
    },
]

SENSATIONAL_PHRASES = {
    "shocking", "shocker", "exposed", "bombshell", "miracle",
    "secret they hide", "mainstream media won't tell", "100% cured",
    "instant cure", "outrage", "catastrophe", "unbelievable",
    "must see", "cover-up", "hoax", "destroying"
}

# --- 2. Analysis Logic ---
def extract_text_from_url(url: str) -> str:
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(url, headers=headers, timeout=8)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        return " ".join(paragraphs)
    except Exception as e:
        return f"ERROR: {e}"

def analyze_article(text: str):
    score = 100.0
    explanations = []
    red_flags = []
    claims_checked = []

    text_lower = text.lower()
    words = re.findall(r"\b\w+\b", text)
    total_words = max(len(words), 1)

    # 1. Sensationalist Language Check
    flagged_terms = [phrase for phrase in SENSATIONAL_PHRASES if phrase in text_lower]
    exclamations = text.count("!")
    caps_words = [w for w in words if len(w) >= 3 and w.isupper()]
    caps_ratio = len(caps_words) / total_words

    sensational_index = min(
        1.0,
        (len(flagged_terms) * 0.25) + (min(exclamations, 5) * 0.08) + (caps_ratio * 1.5)
    )

    if flagged_terms:
        red_flags.append(("HIGH", f"Sensationalist Language: Flagged terms: {', '.join(flagged_terms)}"))
    if exclamations >= 2:
        red_flags.append(("MEDIUM", f"Excessive Exclamation Marks: Found {exclamations} exclamation marks ('!')."))
    if caps_ratio > 0.08:
        red_flags.append(("MEDIUM", f"ALL-CAPS Words: {len(caps_words)} words in ALL CAPS ({int(caps_ratio*100)}% of words)."))

    if sensational_index > 0:
        penalty = round(sensational_index * 25, 1)
        score -= penalty
        explanations.append(f"-{penalty} pts: Sensationalism index is {sensational_index:.2f}.")

    # 2. Fact Database Similarity Check (TF-IDF + Cosine Similarity)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 10]
    if not sentences:
        sentences = [text]

    db_claims = [item["claim"] for item in FACT_DB]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(db_claims + sentences)

    db_vecs = tfidf_matrix[:len(db_claims)]
    sent_vecs = tfidf_matrix[len(db_claims):]
    sim_matrix = cosine_similarity(sent_vecs, db_vecs)

    contradicted_count = 0
    verified_count = 0

    for i, sent in enumerate(sentences):
        best_idx = int(np.argmax(sim_matrix[i]))
        best_sim = float(sim_matrix[i][best_idx])
        if best_sim >= 0.45:
            matched_fact = FACT_DB[best_idx]
            if matched_fact["verdict"] == "false":
                contradicted_count += 1
                claims_checked.append(("CONTRADICTED", best_sim, sent, matched_fact["explanation"]))
            else:
                verified_count += 1
                claims_checked.append(("VERIFIED", best_sim, sent, matched_fact["explanation"]))

    if contradicted_count > 0:
        penalty = contradicted_count * 25
        score -= penalty
        explanations.append(f"-{penalty} pts: {contradicted_count} claim(s) contradict curated fact-checks.")

    if verified_count > 0:
        bonus = min(10, verified_count * 5)
        score = min(100.0, score + bonus)
        explanations.append(f"+{bonus} pts: {verified_count} claim(s) match verified facts.")

    final_score = int(max(0, min(100, round(score))))
    if final_score < 50:
        verdict = "Likely Misinformation"
    elif final_score < 75:
        verdict = "Needs Verification / Mixed"
    else:
        verdict = "Likely Credible"

    return {
        "score": final_score,
        "verdict": verdict,
        "sensational_index": round(sensational_index, 2),
        "explanations": explanations,
        "red_flags": red_flags,
        "claims_checked": claims_checked,
    }

# --- 3. Streamlit UI ---
st.title("🔍 AI Fake News & Misinformation Detector")
st.write("Paste a news article/claim or enter a URL to check its credibility score and red flags.")

input_mode = st.radio("Select Input Type:", ["Paste Text / Claim", "Article URL"], horizontal=True)

user_text = ""
if input_mode == "Paste Text / Claim":
    user_text = st.text_area(
        "Enter news text or claim:",
        height=160,
        placeholder="Example: SHOCKING cover-up! Drinking boiled neem water cures all types of viral fevers within 24 hours!!!"
    )
else:
    url = st.text_input("Enter News Article URL:", placeholder="https://example.com/news-article")
    if url:
        with st.spinner("Fetching article text..."):
            fetched = extract_text_from_url(url)
            if fetched.startswith("ERROR:"):
                st.error(f"Could not fetch URL: {fetched}")
            else:
                user_text = fetched
                st.success("Article fetched successfully!")

if st.button("Analyze Credibility", type="primary"):
    if not user_text.strip():
        st.warning("Please enter some text or a valid URL first.")
    else:
        report = analyze_article(user_text)

        st.divider()
        col1, col2 = st.columns(2)
        col1.metric("Credibility Score", f"{report['score']}/100")
        col2.metric("Sensationalism Index", f"{report['sensational_index']}")

        if report["score"] < 50:
            st.error(f"**Verdict:** {report['verdict']}")
        elif report["score"] < 75:
            st.warning(f"**Verdict:** {report['verdict']}")
        else:
            st.success(f"**Verdict:** {report['verdict']}")

        if report["explanations"]:
            st.subheader("📊 Score Breakdown")
            for exp in report["explanations"]:
                st.write(f"- {exp}")

        if report["red_flags"]:
            st.subheader("🚩 Red Flags Detected")
            for severity, msg in report["red_flags"]:
                st.write(f"- **[{severity}]** {msg}")

        if report["claims_checked"]:
            st.subheader(" Fact-Check Matches")
            for status, sim, claim_txt, reason in report["claims_checked"]:
                badge = "❌ CONTRADICTED" if status == "CONTRADICTED" else "✅ VERIFIED"
                st.info(f"**{badge}** (Similarity: {sim:.2f})\n\n**Text:** {claim_txt}\n\n**Reason:** {reason}")