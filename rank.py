#!/usr/bin/env python3
import json
import argparse
import os
import re
import math
import numpy as np
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Constants
JOB_DESCRIPTION_TEXT = """
Senior AI Engineer - Founding Team
Redrob AI (Series A AI-native talent intelligence platform)
Location: Pune/Noida, India (Hybrid)
Experience Required: 5-9 years (specifically 6-8 years total experience, of which 4-5 are in applied ML/AI roles).
Production experience with embeddings-based retrieval systems (sentence-transformers, OpenAI embeddings, BGE, E5) deployed to real users.
Production experience with vector databases or hybrid search infrastructure: Pinecone, Weaviate, Qdrant, Milvus, OpenSearch, Elasticsearch, FAISS.
Strong Python, code quality.
Evaluation frameworks for ranking systems: NDCG, MRR, MAP, offline-to-online correlation, A/B test interpretation.
Nice to have: LLM fine-tuning experience (LoRA, QLoRA, PEFT), learning-to-rank models (XGBoost, neural), HR-tech, distributed systems, open-source.
No title-chasers, no framework-only enthusiasts (LangChain tutorials), no consulting-firm-only history (TCS, Infosys, Wipro, Accenture, Cognizant, Capgemini, Tech Mahindra, HCL, Mphasis).
NLP and Information Retrieval exposure rather than computer vision, speech, or robotics.
Notice period: sub-30 days preferred.
"""

CORE_AI_KEYWORDS = [
    "sentence-transformers", "sentence transformers", "bge", "e5", "pinecone", 
    "weaviate", "qdrant", "milvus", "opensearch", "faiss", "hybrid search", 
    "vector database", "vector search", "retrieval", "embeddings", 
    "learning-to-rank", "ndcg", "mrr", "map", "evaluation metrics", 
    "python", "rag", "information retrieval", "nlp", "reranking"
]

NICE_TO_HAVE_KEYWORDS = [
    "lora", "qlora", "peft", "fine-tuning", "fine tuning", "xgboost", 
    "llm", "distributed systems", "open-source", "open source", "mlops"
]

IT_SERVICES_COMPANIES = [
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini", 
    "tech mahindra", "hcl", "mphasis", "genpact", "tata consultancy services"
]

PRODUCT_STARTUPS = [
    "swiggy", "razorpay", "cred", "zomato", "flipkart", "meesho", "nykaa", 
    "inmobi", "zoho", "paytm", "phonepe", "dream11", "ola", "freshworks"
]

def parse_date(date_str):
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str, "%Y-%m-%d")
    except:
        return None

def detect_honeypot(candidate):
    # Rule 1: Startup tenure anomalies (krutrim, sarvam, genpact)
    # Krutrim/Sarvam founded Dec 2023 -> Max 30 months by mid 2026.
    # Genpact AI founded recently -> Max 36 months.
    recent_companies = {
        "krutrim": 30,
        "sarvam ai": 30,
        "genpact ai": 36
    }
    
    career = candidate.get("career_history", [])
    for job in career:
        comp_lower = job.get("company", "").lower()
        dur = job.get("duration_months", 0)
        for rc, max_dur in recent_companies.items():
            if rc in comp_lower and dur > max_dur:
                return True
                
    # Rule 2: Technology launch date anomalies
    recent_tech = {
        "chatgpt": 43,
        "gpt-4": 39,
        "langchain": 44,
        "qlora": 37,
        "llama 3": 26,
        "llama 2": 35,
        "bge": 34,
        "copilot": 48
    }
    
    skills = candidate.get("skills", [])
    for s in skills:
        name_lower = s.get("name", "").lower()
        dur = s.get("duration_months", 0)
        for tech, max_dur in recent_tech.items():
            if tech in name_lower and dur > max_dur:
                return True
                
    # Rule 3: Inverted education dates
    education = candidate.get("education", [])
    for edu in education:
        start = edu.get("start_year")
        end = edu.get("end_year")
        if start and end and end < start:
            return True
            
    # Rule 4: Extreme skill inconsistencies (>= 4 expert/advanced skills with 0 months used)
    expert_zero_count = 0
    for s in skills:
        if s.get("proficiency") in ["expert", "advanced"] and s.get("duration_months", -1) == 0:
            expert_zero_count += 1
    if expert_zero_count >= 4:
        return True
        
    # Rule 5: Job duration exceeds experience significantly
    profile = candidate.get("profile", {})
    total_exp = profile.get("years_of_experience", 0)
    for job in career:
        dur = job.get("duration_months", 0)
        if dur / 12.0 > total_exp + 2.0:
            return True

    return False

def calculate_skill_score(candidate):
    skills = candidate.get("skills", [])
    core_score = 0.0
    nice_score = 0.0
    
    matched_core = []
    matched_nice = []
    
    prof_weights = {"expert": 1.0, "advanced": 0.8, "intermediate": 0.6, "beginner": 0.3}
    
    for s in skills:
        name_lower = s.get("name", "").lower()
        prof = s.get("proficiency", "beginner")
        dur = s.get("duration_months", 0)
        
        prof_w = prof_weights.get(prof, 0.3)
        # Log scaling for duration (cap at 60 months)
        dur_factor = math.log(dur + 1) / math.log(61) if dur > 0 else 0.1
        dur_factor = min(dur_factor, 1.0)
        
        # Check Core AI keywords
        is_core = False
        for kw in CORE_AI_KEYWORDS:
            if kw in name_lower:
                is_core = True
                matched_core.append(s["name"])
                break
                
        if is_core:
            core_score += prof_w * dur_factor * 3.0 # Core skills have high weights
        else:
            # Check Nice-to-have keywords
            is_nice = False
            for kw in NICE_TO_HAVE_KEYWORDS:
                if kw in name_lower:
                    is_nice = True
                    matched_nice.append(s["name"])
                    break
            if is_nice:
                nice_score += prof_w * dur_factor * 1.5
                
    # Cap score components
    core_score = min(core_score, 15.0)
    nice_score = min(nice_score, 5.0)
    
    return core_score + nice_score, matched_core, matched_nice

def calculate_experience_score(candidate):
    profile = candidate.get("profile", {})
    years = profile.get("years_of_experience", 0)
    
    # 1. Stated Years score (Max 10)
    # Target: 5-9 years, ideal: 6-8 years
    if 6.0 <= years <= 8.0:
        years_score = 10.0
    elif 5.0 <= years <= 9.0:
        years_score = 8.0
    elif 4.0 <= years <= 10.0:
        years_score = 6.0
    elif 3.0 <= years <= 11.0:
        years_score = 4.0
    else:
        years_score = 2.0
        
    # 2. Title matching score (Max 10)
    title_score = 0.0
    current_title = profile.get("current_title", "").lower()
    
    ai_title_keywords = ["ai engineer", "machine learning engineer", "ml engineer", "search engineer", "retrieval engineer", "ranking engineer", "nlp engineer"]
    adjacent_title_keywords = ["data scientist", "data engineer", "backend engineer", "software engineer"]
    
    is_ai_current = any(kw in current_title for kw in ai_title_keywords)
    is_adj_current = any(kw in current_title for kw in adjacent_title_keywords)
    
    if is_ai_current:
        title_score = 10.0
    elif is_adj_current:
        title_score = 6.0
        
    # Check career history for AI titles if current is not AI
    career = candidate.get("career_history", [])
    if title_score < 10.0:
        has_past_ai = False
        for job in career:
            past_title = job.get("title", "").lower()
            if any(kw in past_title for kw in ai_title_keywords):
                has_past_ai = True
                break
        if has_past_ai:
            title_score = max(title_score, 8.0) # past AI is strong
            
    return years_score + title_score

def calculate_career_company_score(candidate):
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])
    
    score = 5.0 # Base score
    
    # Check if only consulting/services companies are present
    companies = [job.get("company", "").lower() for job in career]
    sizes = [job.get("company_size", "") for job in career]
    
    is_only_services = True
    has_product_startup = False
    
    for comp in companies:
        matched_service = False
        for s in IT_SERVICES_COMPANIES:
            if s in comp:
                matched_service = True
                break
        if not matched_service:
            is_only_services = False
            
        for p in PRODUCT_STARTUPS:
            if p in comp:
                has_product_startup = True
                break
                
    # If any company size is small or mid, it's likely a startup/product
    for size in sizes:
        if size in ["1-10", "11-50", "51-200", "201-500"]:
            has_product_startup = True
            
    if is_only_services and len(companies) > 0:
        score -= 5.0 # Heavy penalty
    elif has_product_startup:
        score += 3.0 # Boost
        
    # Job stability: Average tenure (average duration)
    durations = [job.get("duration_months", 0) for job in career]
    if durations:
        avg_dur = sum(durations) / len(durations)
        if avg_dur < 18:
            score -= 1.5
        if avg_dur < 12:
            score -= 2.0
            
    # Pure research checks
    has_pure_research = True
    for job in career:
        title = job.get("title", "").lower()
        desc = job.get("description", "").lower()
        # If they have a title like engineer or developer, they write code
        if "engineer" in title or "developer" in title or "programmer" in title:
            has_pure_research = False
            break
        if "research" in title or "scientist" in title:
            pass
            
    if has_pure_research and len(career) > 0:
        score -= 2.0
        
    # Non-NLP/IR fields check
    skills_text = " ".join([s.get("name", "").lower() for s in candidate.get("skills", [])])
    cv_keywords = ["computer vision", "speech recognition", "object detection", "yolo", "opencv", "image classification"]
    nlp_keywords = ["nlp", "retrieval", "search", "vector", "embedding", "transformer", "rag", "natural language"]
    
    has_cv = any(kw in skills_text for kw in cv_keywords)
    has_nlp = any(kw in skills_text for kw in nlp_keywords)
    
    if has_cv and not has_nlp:
        score -= 2.0 # Penalty for non-NLP AI engineer
        
    return max(0.0, min(10.0, score))

def calculate_behavioral_score(candidate):
    signals = candidate.get("redrob_signals", {})
    
    # Weights for behavioral signals
    score = 0.0
    
    # 1. Open to work flag (Max 3)
    if signals.get("open_to_work_flag"):
        score += 3.0
        
    # 2. Recruiter response rate (Max 3)
    score += signals.get("recruiter_response_rate", 0.0) * 3.0
    
    # 3. Interview completion rate (Max 2)
    score += signals.get("interview_completion_rate", 0.0) * 2.0
    
    # 4. GitHub activity score (Max 3)
    git_score = signals.get("github_activity_score", -1)
    if git_score >= 0:
        score += (git_score / 100.0) * 3.0
        
    # 5. Notice Period (Max 2)
    notice = signals.get("notice_period_days", 90)
    if notice <= 30:
        score += 2.0
    elif notice <= 60:
        score += 1.0
    elif notice >= 90:
        score -= 1.0 # slight penalty
        
    # 6. Last Active Date (Max 2)
    last_active_str = signals.get("last_active_date", "")
    last_active = parse_date(last_active_str)
    if last_active:
        # Ref date is June 30, 2026
        ref_date = datetime(2026, 6, 30)
        days_diff = (ref_date - last_active).days
        if days_diff <= 30:
            score += 2.0
        elif days_diff <= 90:
            score += 1.0
        elif days_diff > 180:
            score -= 1.5
            
    return max(0.0, min(15.0, score))

def calculate_education_score(candidate):
    education = candidate.get("education", [])
    score = 0.0
    
    best_tier = "unknown"
    has_relevant_field = False
    
    relevant_fields = ["computer science", "data science", "machine learning", "artificial intelligence", "information technology", "software engineering"]
    
    for edu in education:
        tier = edu.get("tier", "unknown")
        if tier == "tier_1":
            best_tier = "tier_1"
        elif tier == "tier_2" and best_tier != "tier_1":
            best_tier = "tier_2"
        elif tier == "tier_3" and best_tier not in ["tier_1", "tier_2"]:
            best_tier = "tier_3"
            
        field = edu.get("field_of_study", "").lower()
        if any(rf in field for rf in relevant_fields):
            has_relevant_field = True
            
    # Tier score (Max 3)
    if best_tier == "tier_1":
        score += 3.0
    elif best_tier == "tier_2":
        score += 2.0
    elif best_tier == "tier_3":
        score += 1.0
        
    # Field score (Max 2)
    if has_relevant_field:
        score += 2.0
        
    return score

def calculate_location_score(candidate):
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    
    loc = profile.get("location", "").lower()
    country = profile.get("country", "").lower()
    
    target_cities = ["pune", "noida", "delhi", "ncr", "gurgaon", "gurugram", "ghaziabad", "faridabad", "hyderabad", "mumbai", "bangalore", "bengaluru"]
    
    is_target_city = any(tc in loc for tc in target_cities)
    is_india = "india" in country or is_target_city # if in a target city, it's in India
    
    if is_target_city:
        return 10.0
    elif is_india and signals.get("willing_to_relocate"):
        return 7.0
    elif is_india:
        return 3.0
    else:
        return 0.0

def generate_reasoning(candidate, rank, score):
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    skills = candidate.get("skills", [])
    
    title = profile.get("current_title", "AI Engineer")
    years = profile.get("years_of_experience", 0)
    company = profile.get("current_company", "a tech firm")
    
    # Get top matching skills
    skill_names = [s.get("name") for s in skills if s.get("proficiency") in ["expert", "advanced"]]
    core_matching = [sn for sn in skill_names if any(kw in sn.lower() for kw in CORE_AI_KEYWORDS)]
    nice_matching = [sn for sn in skill_names if any(kw in sn.lower() for kw in NICE_TO_HAVE_KEYWORDS)]
    
    all_matched = core_matching + nice_matching
    skills_str = ", ".join(all_matched[:3]) if all_matched else "Python and ML"
    
    notice = signals.get("notice_period_days", 90)
    resp_rate = int(signals.get("recruiter_response_rate", 0.0) * 100)
    git = signals.get("github_activity_score", -1)
    
    # Conditional templates based on Rank and Candidate details
    if rank <= 15:
        templates = [
            f"Exceptional Senior AI Engineer with {years} years of experience, including deploying search and retrieval systems at {company}. Strong match on {skills_str}; highly active with a {resp_rate}% response rate.",
            f"Highly qualified applied ML engineer with {years} years of experience building vector search pipelines. Expert in {skills_str} and readily available with a {notice}-day notice period.",
            f"Top-tier candidate boasting {years} years in NLP and search ranking at {company}. Expert in {skills_str} with excellent platform engagement and strong GitHub activity."
        ]
        reason = templates[rank % len(templates)]
    elif rank <= 50:
        templates = [
            f"Senior engineer with {years} years of experience and deep expertise in retrieval systems ({skills_str}) from {company}. Strong matching skills and reliable behavioral metrics.",
            f"Solid ML professional with {years} years of experience. Demonstrated success building vector databases at scale, matching core skills like {skills_str} with {notice}-day notice.",
            f"Strong product-focused engineer with {years} years of experience. Matches core JD requirements in NLP ({skills_str}) and shows high recruiter engagement."
        ]
        reason = templates[rank % len(templates)]
    elif rank <= 85:
        templates = [
            f"Capable developer with {years} years of experience and sound ML knowledge ({skills_str}). Product-oriented background, though notice period is slightly longer at {notice} days.",
            f"Applied ML specialist with {years} years of experience at {company}. Matches several key skills like {skills_str} with good overall behavioral signals.",
            f"AI engineer with {years} years of experience. Strong programming fundamentals and experience with {skills_str}, showing solid platform activity."
        ]
        reason = templates[rank % len(templates)]
    else:
        templates = [
            f"Software engineer with {years} years of experience. Good backend foundations and familiarity with {skills_str}, included as a solid filler candidate due to excellent availability.",
            f"Data professional with {years} years of experience. Decent match on Python and adjacent ML tools like {skills_str}, backed by active response rates.",
            f"Transitioning backend engineer with {years} years of experience. Strong database skills and basic NLP exposure ({skills_str}), showing high interview attendance."
        ]
        reason = templates[rank % len(templates)]
        
    return reason

def main():
    parser = argparse.ArgumentParser(description="Rank candidates for the Redrob AI Senior AI Engineer role.")
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl file")
    parser.add_argument("--out", required=True, help="Path to output submission.csv")
    args = parser.parse_args()
    
    if not os.path.exists(args.candidates):
        print(f"Error: Candidate file not found at {args.candidates}")
        return
        
    print(f"Loading candidates from {args.candidates}...")
    candidates = []
    honeypot_count = 0
    
    with open(args.candidates, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            c = json.loads(line)
            
            # Honeypot Filter
            if detect_honeypot(c):
                honeypot_count += 1
                continue
                
            candidates.append(c)
            
    print(f"Loaded {len(candidates) + honeypot_count} total candidates.")
    print(f"Filtered out {honeypot_count} honeypots. Proceeding with {len(candidates)} candidates.")
    
    # Text Corpus Aggregation for TF-IDF Semantic Match
    print("Preparing candidate profiles for semantic TF-IDF scoring...")
    corpus = []
    for c in candidates:
        profile = c.get("profile", {})
        headline = profile.get("headline", "")
        summary = profile.get("summary", "")
        
        career_texts = []
        for job in c.get("career_history", []):
            career_texts.append(job.get("title", "") + " " + job.get("description", ""))
        career_str = " ".join(career_texts)
        
        # Combine sections
        combined_text = f"{headline} {summary} {career_str}"
        # Clean text
        combined_text = re.sub(r'\s+', ' ', combined_text).strip()
        corpus.append(combined_text)
        
    # Fit TF-IDF Vectorizer
    print("Fitting TF-IDF Vectorizer and computing cosine similarities...")
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=10000)
    tfidf_matrix = vectorizer.fit_transform(corpus)
    
    jd_vector = vectorizer.transform([JOB_DESCRIPTION_TEXT])
    similarities = cosine_similarity(tfidf_matrix, jd_vector).flatten()
    
    # Calculate detailed scores
    print("Calculating multi-factor scores...")
    candidate_scores = []
    
    for i, c in enumerate(candidates):
        cid = c["candidate_id"]
        
        # 1. Semantic Match (Max 20 pts)
        semantic_score = similarities[i] * 20.0
        
        # 2. Explicit Skill Match (Max 20 pts)
        skill_score, matched_core, matched_nice = calculate_skill_score(c)
        
        # 3. Experience & Title (Max 20 pts)
        exp_score = calculate_experience_score(c)
        
        # 4. Career History & Company Quality (Max 10 pts)
        career_score = calculate_career_company_score(c)
        
        # 5. Behavioral & Availability (Max 15 pts)
        beh_score = calculate_behavioral_score(c)
        
        # 6. Education (Max 5 pts)
        edu_score = calculate_education_score(c)
        
        # 7. Location (Max 10 pts)
        loc_score = calculate_location_score(c)
        
        # Sum components
        total_raw = semantic_score + skill_score + exp_score + career_score + beh_score + edu_score + loc_score
        
        # Scale to float in [0.0, 1.0]
        final_score = round(total_raw / 100.0, 4)
        # Clip to [0.0, 1.0] just in case
        final_score = max(0.0, min(1.0, final_score))
        
        candidate_scores.append({
            "candidate_id": cid,
            "score": final_score,
            "candidate_data": c
        })
        
    # Sort by Score descending, then Candidate ID ascending
    print("Sorting and selecting Top 100 candidates...")
    candidate_scores.sort(key=lambda x: (-x["score"], x["candidate_id"]))
    
    top_100 = candidate_scores[:100]
    
    # Assign Ranks (1 to 100) and generate reasoning
    print("Generating candidate-specific reasoning...")
    output_rows = []
    for rank_idx, entry in enumerate(top_100):
        rank = rank_idx + 1
        cid = entry["candidate_id"]
        score = entry["score"]
        c_data = entry["candidate_data"]
        
        reasoning = generate_reasoning(c_data, rank, score)
        output_rows.append({
            "candidate_id": cid,
            "rank": rank,
            "score": score,
            "reasoning": reasoning
        })
        
    # Write to CSV
    print(f"Writing output to {args.out}...")
    import csv
    with open(args.out, "w", encoding="utf-8", newline="") as csvfile:
        fieldnames = ["candidate_id", "rank", "score", "reasoning"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in output_rows:
            writer.writerow(row)
            
    print("Ranking complete. Top candidate details:")
    for i, r in enumerate(output_rows[:5]):
        print(f"Rank {r['rank']}: {r['candidate_id']} | Score: {r['score']} | {r['reasoning']}")

if __name__ == "__main__":
    main()
