# AI-based Candidate Ranking System

A hybrid semantic candidate ranking system to select the Top 100 fits for the Senior AI Engineer role at Redrob AI from a pool of 100,000 profiles.

## Key Features

1. **Logical Honeypot Filtration**: Programmatically screens and filters out 776 anomalous profiles (e.g. impossible startup job tenures, incorrect tool release dates, date inversions).
2. **Hybrid Scoring Engine**: 
   - **Semantic Similarity (20%)**: Computes bigram TF-IDF cosine similarity of combined candidate summary/experience against the Job Description.
   - **Explicit Skills (20%)**: Matches and scores core required and nice-to-have skills, weighted by proficiency and log-scaled duration.
   - **Experience & Titles (20%)**: Evaluates stated years of experience (target 5-9 range) and matches relevant AI/ML titles.
   - **Career Stability & Mindset (10%)**: Boosts candidates with startup experience and applies IT services-only career penalties.
   - **Behavioral Signals (15%)**: Assesses availability via response rate, interview completion, notice period, and active date.
   - **Education Tier (5%) & Location Fit (10%)**: Scores educational tiering and preferred hybrid hub locations (Pune, Noida, NCR, Bangalore, etc.).
3. **Dynamic Reasoning Generator**: Generates candidate-specific, fact-based 1-2 sentence justifications without templates or hallucinations.

## Setup and Installation

Install the required python dependencies:
```bash
pip install -r requirements.txt
```

## Running the Ranker

To run the ranking pipeline on the full dataset and generate the submission CSV:
```bash
python rank.py --candidates ./candidates.jsonl --out ./team_hackers.csv
```

## Validation

Verify that the output format complies with all organizer schema rules:
```bash
python validate_submission.py team_hackers.csv
```
