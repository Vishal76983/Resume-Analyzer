"""Pandas and NumPy data processing for skill categorization and job-role matching."""

from __future__ import annotations

from typing import Dict, List, Tuple
from urllib.parse import urlparse

import numpy as np
import pandas as pd

# Canonical skill alias normalization map
SKILL_ALIASES: Dict[str, str] = {
    "py": "Python",
    "python3": "Python",
    "js": "JavaScript",
    "ecmascript": "JavaScript",
    "ts": "TypeScript",
    "reactjs": "React",
    "react.js": "React",
    "nextjs": "Next.js",
    "vuejs": "Vue.js",
    "angularjs": "Angular",
    "nodejs": "Node.js",
    "node": "Node.js",
    "expressjs": "Express.js",
    "express": "Express.js",
    "html5": "HTML",
    "css3": "CSS",
    "tailwind": "Tailwind CSS",
    "tailwindcss": "Tailwind CSS",
    "bootstrap5": "Bootstrap",
    "postgres": "PostgreSQL",
    "mongo": "MongoDB",
    "mysql8": "MySQL",
    "sqlite3": "SQLite",
    "sklearn": "Scikit-Learn",
    "scikit learn": "Scikit-Learn",
    "tf": "TensorFlow",
    "pytorch": "PyTorch",
    "ml": "Machine Learning",
    "dl": "Deep Learning",
    "nlp": "NLP",
    "genai": "Generative AI",
    "llm": "LLMs",
    "llms": "LLMs",
    "k8s": "Kubernetes",
    "gcp": "Google Cloud",
    "amazon web services": "AWS",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "github": "GitHub",
    "gitlab": "GitLab",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "rest": "REST APIs",
    "rest api": "REST APIs",
    "restful apis": "REST APIs",
    "cpp": "C++",
    "c plus plus": "C++",
    "csharp": "C#",
    "dotnet": ".NET",
    "oop": "Object-Oriented Programming",
    "dsa": "Data Structures & Algorithms",
}

# Deterministic taxonomy mapping normalized lowercase skill -> category
SKILL_CATEGORY_RULES: Dict[str, List[str]] = {
    "Programming Languages": [
        "python", "java", "javascript", "typescript", "c", "c++", "c#", "go", "golang",
        "rust", "ruby", "php", "swift", "kotlin", "r", "scala", "sql", "bash", "shell",
        "matlab", "dart", "perl",
    ],
    "Web & Frontend": [
        "html", "css", "react", "next.js", "angular", "vue.js", "svelte", "tailwind css",
        "bootstrap", "sass", "webpack", "vite", "redux", "jquery", "responsive design",
        "ui/ux", "figma",
    ],
    "Backend & APIs": [
        "flask", "django", "fastapi", "node.js", "express.js", "spring", "spring boot",
        ".net", "asp.net", "graphql", "rest apis", "microservices", "grpc", "celery",
        "laravel", "ruby on rails",
    ],
    "Data Science & AI": [
        "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "keras", "machine learning",
        "deep learning", "nlp", "computer vision", "generative ai", "llms", "langchain",
        "data analysis", "data visualization", "matplotlib", "seaborn", "plotly", "tableau",
        "power bi", "statistics", "feature engineering", "opencv", "hugging face", "spark",
    ],
    "Databases & Storage": [
        "postgresql", "mysql", "sqlite", "mongodb", "redis", "oracle", "sql server",
        "dynamodb", "firebase", "elasticsearch", "cassandra", "snowflake", "bigquery",
    ],
    "Cloud & DevOps": [
        "aws", "azure", "google cloud", "docker", "kubernetes", "terraform", "ansible",
        "jenkins", "github actions", "ci/cd", "linux", "nginx", "apache", "prometheus",
        "grafana", "serverless",
    ],
    "Tools & Engineering": [
        "git", "github", "gitlab", "vs code", "postman", "jira", "jupyter", "excel",
        "pytest", "junit", "selenium", "playwright", "object-oriented programming",
        "data structures & algorithms", "system design", "agile", "scrum",
    ],
}

# Benchmark role skill matrix used by Pandas/NumPy for deterministic matching
# Each role maps to {"core": [...], "supporting": [...]}
ROLE_SKILL_BENCHMARKS: Dict[str, Dict[str, List[str]]] = {
    "Software Engineer": {
        "core": ["Python", "Java", "Data Structures & Algorithms", "Object-Oriented Programming", "Git", "SQL"],
        "supporting": ["REST APIs", "Docker", "Linux", "System Design", "CI/CD", "Unit Testing"],
    },
    "Backend Developer": {
        "core": ["Python", "Flask", "Django", "FastAPI", "Node.js", "SQL", "REST APIs"],
        "supporting": ["PostgreSQL", "Docker", "Redis", "Git", "Microservices", "Linux"],
    },
    "Frontend Developer": {
        "core": ["HTML", "CSS", "JavaScript", "TypeScript", "React"],
        "supporting": ["Next.js", "Tailwind CSS", "Git", "REST APIs", "Figma", "Responsive Design"],
    },
    "Full Stack Developer": {
        "core": ["HTML", "CSS", "JavaScript", "React", "Node.js", "Python", "SQL"],
        "supporting": ["Flask", "Express.js", "PostgreSQL", "MongoDB", "Docker", "Git", "REST APIs"],
    },
    "Data Scientist": {
        "core": ["Python", "Pandas", "NumPy", "Scikit-Learn", "Machine Learning", "SQL", "Statistics"],
        "supporting": ["Matplotlib", "Seaborn", "TensorFlow", "PyTorch", "Deep Learning", "Jupyter"],
    },
    "Machine Learning Engineer": {
        "core": ["Python", "Machine Learning", "Deep Learning", "PyTorch", "TensorFlow", "Scikit-Learn"],
        "supporting": ["Pandas", "NumPy", "Docker", "MLOps", "FastAPI", "AWS", "Git"],
    },
    "AI Engineer": {
        "core": ["Python", "Generative AI", "LLMs", "NLP", "PyTorch", "REST APIs"],
        "supporting": ["FastAPI", "LangChain", "Docker", "Vector Databases", "Pandas", "Git"],
    },
    "Data Analyst": {
        "core": ["SQL", "Python", "Pandas", "Excel", "Data Visualization", "Power BI"],
        "supporting": ["Tableau", "NumPy", "Statistics", "Matplotlib", "BigQuery", "Data Cleaning"],
    },
    "DevOps Engineer": {
        "core": ["Linux", "Docker", "Kubernetes", "CI/CD", "AWS", "Git"],
        "supporting": ["Terraform", "Jenkins", "GitHub Actions", "Python", "Bash", "Monitoring"],
    },
    "Cloud Engineer": {
        "core": ["AWS", "Google Cloud", "Azure", "Linux", "Docker", "Networking"],
        "supporting": ["Terraform", "Kubernetes", "Python", "CI/CD", "IAM", "Security"],
    },
    "Cybersecurity Analyst": {
        "core": ["Network Security", "Linux", "SIEM", "Vulnerability Assessment", "Python"],
        "supporting": ["Firewalls", "Incident Response", "Wireshark", "OWASP", "Risk Assessment"],
    },
    "QA Automation Engineer": {
        "core": ["Python", "Java", "Selenium", "Playwright", "Automated Testing", "REST APIs"],
        "supporting": ["Pytest", "CI/CD", "Git", "SQL", "Postman", "Agile"],
    },
    "Mobile App Developer": {
        "core": ["Kotlin", "Swift", "Flutter", "React Native", "REST APIs", "Git"],
        "supporting": ["Firebase", "SQLite", "UI/UX", "Mobile Testing", "CI/CD"],
    },
}

TRUSTED_CERT_FALLBACK_URLS: Dict[str, str] = {
    "aws": "https://aws.amazon.com/certification/",
    "google cloud": "https://cloud.google.com/learn/certification",
    "google": "https://grow.google/certificates/",
    "microsoft": "https://learn.microsoft.com/en-us/credentials/",
    "azure": "https://learn.microsoft.com/en-us/credentials/",
    "coursera": "https://www.coursera.org/professional-certificates",
    "deeplearning.ai": "https://www.deeplearning.ai/courses/",
    "cisco": "https://www.cisco.com/site/us/en/learn/training-certifications/index.html",
    "comptia": "https://www.comptia.org/certifications",
    "oracle": "https://education.oracle.com/certification",
    "kubernetes": "https://training.linuxfoundation.org/certification/",
    "cncf": "https://training.linuxfoundation.org/certification/",
    "docker": "https://training.docker.com/",
    "meta": "https://www.coursera.org/meta",
    "ibm": "https://www.coursera.org/ibm",
    "tensorflow": "https://www.tensorflow.org/certificate",
}


def normalize_skill(skill: str) -> str:
    """Standardize skill casing and common abbreviations."""
    cleaned = " ".join(str(skill).strip().split())
    if not cleaned:
        return ""
    lower = cleaned.lower()
    if lower in SKILL_ALIASES:
        return SKILL_ALIASES[lower]
    return cleaned


def categorize_skill(skill: str, source_group: str) -> str:
    """Assign a consistent skill category using taxonomy rules and source group."""
    lower = skill.lower()
    if source_group == "Soft Skills":
        return "Soft Skills"

    for category, keywords in SKILL_CATEGORY_RULES.items():
        if lower in keywords:
            return category

    # Substring heuristics for compound skill names (e.g., "AWS Lambda", "React Router")
    if any(k in lower for k in ("aws", "azure", "gcp", "cloud", "docker", "kubernetes", "devops", "ci/cd")):
        return "Cloud & DevOps"
    if any(k in lower for k in ("sql", "mongo", "redis", "database", "postgres", "firebase")):
        return "Databases & Storage"
    if any(k in lower for k in ("machine learning", "deep learning", "ai", "nlp", "data", "analytics", "ml")):
        return "Data Science & AI"
    if any(k in lower for k in ("react", "angular", "vue", "html", "css", "frontend", "ui", "ux")):
        return "Web & Frontend"
    if any(k in lower for k in ("api", "flask", "django", "fastapi", "spring", "node", "backend")):
        return "Backend & APIs"

    if source_group == "Programming Languages":
        return "Programming Languages"
    if source_group == "Tools & Technologies":
        return "Tools & Engineering"
    return "Technical & Domain"


def _build_skills_dataframe(extracted: dict) -> pd.DataFrame:
    """Convert extracted skill lists into a deduplicated, categorized Pandas DataFrame."""
    rows: List[dict] = []
    source_mapping = [
        ("Programming Languages", extracted.get("programming_languages", [])),
        ("Technical Skills", extracted.get("technical_skills", [])),
        ("Tools & Technologies", extracted.get("tools_and_technologies", [])),
        ("Soft Skills", extracted.get("soft_skills", [])),
    ]

    # Also capture explicit project technologies into the candidate skill pool
    project_techs: List[str] = []
    for project in extracted.get("projects", []):
        project_techs.extend(project.get("technologies", []) or [])
    if project_techs:
        source_mapping.append(("Tools & Technologies", project_techs))

    for source_group, items in source_mapping:
        for raw_skill in items or []:
            norm = normalize_skill(raw_skill)
            if not norm:
                continue
            rows.append(
                {
                    "skill": norm,
                    "skill_key": norm.lower(),
                    "source_group": source_group,
                    "category": categorize_skill(norm, source_group),
                }
            )

    if not rows:
        return pd.DataFrame(columns=["skill", "skill_key", "source_group", "category"])

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["skill_key"], keep="first").reset_index(drop=True)
    return df


def _find_benchmark_key(job_title: str) -> str | None:
    """Match a recommended job title to a curated benchmark role when available."""
    title_lower = job_title.lower().strip()
    for role_name in ROLE_SKILL_BENCHMARKS:
        if role_name.lower() == title_lower:
            return role_name

    # Partial keyword match for variations like "Junior Data Scientist" or "Python Backend Engineer"
    keyword_map = [
        ("full stack", "Full Stack Developer"),
        ("fullstack", "Full Stack Developer"),
        ("backend", "Backend Developer"),
        ("frontend", "Frontend Developer"),
        ("front-end", "Frontend Developer"),
        ("machine learning", "Machine Learning Engineer"),
        ("ml engineer", "Machine Learning Engineer"),
        ("ai engineer", "AI Engineer"),
        ("generative ai", "AI Engineer"),
        ("data scientist", "Data Scientist"),
        ("data analyst", "Data Analyst"),
        ("business analyst", "Data Analyst"),
        ("devops", "DevOps Engineer"),
        ("site reliability", "DevOps Engineer"),
        ("cloud", "Cloud Engineer"),
        ("cyber", "Cybersecurity Analyst"),
        ("security", "Cybersecurity Analyst"),
        ("qa", "QA Automation Engineer"),
        ("test", "QA Automation Engineer"),
        ("mobile", "Mobile App Developer"),
        ("android", "Mobile App Developer"),
        ("ios", "Mobile App Developer"),
        ("software", "Software Engineer"),
    ]
    for keyword, target_role in keyword_map:
        if keyword in title_lower:
            return target_role
    return None


def _skill_matches_pool(req_skill_key: str, candidate_keys: set[str]) -> bool:
    """Check exact or clean token/alias match between a required skill and candidate skills."""
    if req_skill_key in candidate_keys:
        return True
    # Allow matching multi-word skill if candidate explicitly holds an equivalent substring token
    for cand in candidate_keys:
        if len(req_skill_key) >= 4 and len(cand) >= 4:
            if req_skill_key in cand or cand in req_skill_key:
                return True
    return False


def _evaluate_job_roles(extracted: dict, skills_df: pd.DataFrame) -> List[dict]:
    """Use Pandas & NumPy to compute deterministic skill match percentages per job role."""
    candidate_keys = set(skills_df["skill_key"].tolist()) if not skills_df.empty else set()
    raw_roles = extracted.get("recommended_roles", []) or []

    # Fallback if Gemini returned no roles
    if not raw_roles:
        raw_roles = [
            {
                "job_title": "Software Engineer",
                "required_skills": ROLE_SKILL_BENCHMARKS["Software Engineer"]["core"],
                "role_fit_reason": "Evaluated against foundational software engineering competencies.",
            }
        ]

    evaluated_rows: List[dict] = []
    seen_titles: set[str] = set()

    for role in raw_roles:
        title = (role.get("job_title") or "Software Engineer").strip()
        if title.lower() in seen_titles:
            continue
        seen_titles.add(title.lower())

        gemini_req = [normalize_skill(s) for s in (role.get("required_skills") or []) if normalize_skill(s)]
        benchmark_key = _find_benchmark_key(title)

        core_skills: List[str] = []
        supporting_skills: List[str] = []

        if benchmark_key:
            bench = ROLE_SKILL_BENCHMARKS[benchmark_key]
            core_skills = [normalize_skill(s) for s in bench["core"]]
            supporting_skills = [normalize_skill(s) for s in bench["supporting"]]
            # Include any extra role-specific skills proposed by Gemini
            known_keys = {s.lower() for s in core_skills + supporting_skills}
            for extra in gemini_req:
                if extra.lower() not in known_keys:
                    supporting_skills.append(extra)
                    known_keys.add(extra.lower())
        else:
            # First half treated as core (weight 1.5), remainder supporting (weight 1.0)
            split_idx = max(1, len(gemini_req) // 2)
            core_skills = gemini_req[:split_idx]
            supporting_skills = gemini_req[split_idx:]

        combined_skills: List[Tuple[str, float]] = (
            [(s, 1.5) for s in core_skills] + [(s, 1.0) for s in supporting_skills]
        )

        # Deduplicate while preserving highest weight
        dedup_map: Dict[str, Tuple[str, float]] = {}
        for skill_name, weight in combined_skills:
            key = skill_name.lower()
            if key not in dedup_map or weight > dedup_map[key][1]:
                dedup_map[key] = (skill_name, weight)

        if not dedup_map:
            continue

        req_names = [v[0] for v in dedup_map.values()]
        req_keys = list(dedup_map.keys())
        weights = np.array([v[1] for v in dedup_map.values()], dtype=np.float64)
        presence = np.array(
            [1.0 if _skill_matches_pool(k, candidate_keys) else 0.0 for k in req_keys],
            dtype=np.float64,
        )

        total_weight = float(np.sum(weights))
        matched_weight = float(np.dot(presence, weights))
        match_pct = float(np.round((matched_weight / total_weight) * 100.0, 1)) if total_weight > 0 else 0.0

        matching_skills = [name for name, hit in zip(req_names, presence) if hit == 1.0]
        missing_skills = [name for name, hit in zip(req_names, presence) if hit == 0.0]

        fit_reason = (role.get("role_fit_reason") or "").strip()
        explanation = (
            f"Matched {len(matching_skills)} of {len(req_names)} benchmark skills "
            f"({match_pct:.1f}% weighted skill coverage)."
        )
        if fit_reason:
            explanation = f"{explanation} {fit_reason}"

        evaluated_rows.append(
            {
                "job_title": title,
                "matching_skills": matching_skills,
                "missing_skills": missing_skills,
                "match_percentage": match_pct,
                "matched_count": len(matching_skills),
                "required_count": len(req_names),
                "explanation": explanation,
            }
        )

    if not evaluated_rows:
        return []

    roles_df = pd.DataFrame(evaluated_rows)
    roles_df = roles_df.sort_values(
        by=["match_percentage", "matched_count"],
        ascending=[False, False],
    ).reset_index(drop=True)
    return roles_df.to_dict(orient="records")


def _sanitize_certifications(raw_certs: List[dict]) -> List[dict]:
    """Ensure certification objects are clean and URLs are safe http/https links."""
    cleaned: List[dict] = []
    for cert in raw_certs or []:
        name = (cert.get("certification_name") or "").strip()
        if not name:
            continue
        provider = (cert.get("provider") or "").strip()
        related_skill = (cert.get("related_skill") or "Career Development").strip()
        reason = (cert.get("reason") or "").strip()
        raw_url = (cert.get("official_url") or "").strip()

        valid_url = ""
        if raw_url:
            parsed = urlparse(raw_url)
            if parsed.scheme in ("http", "https") and parsed.netloc:
                valid_url = raw_url

        if not valid_url:
            lookup_text = f"{provider} {name}".lower()
            for keyword, fallback_url in TRUSTED_CERT_FALLBACK_URLS.items():
                if keyword in lookup_text:
                    valid_url = fallback_url
                    break

        cleaned.append(
            {
                "certification_name": name,
                "provider": provider,
                "related_skill": related_skill,
                "reason": reason,
                "official_url": valid_url,
            }
        )
    return cleaned


def _compute_completeness_score(extracted: dict, skills_df: pd.DataFrame) -> dict:
    """Use NumPy weighted scoring to calculate resume completeness across sections."""
    has_contact = 1.0 if (extracted.get("email") or extracted.get("phone")) else 0.0
    has_education = 1.0 if len(extracted.get("education") or []) > 0 else 0.0
    skill_count = len(skills_df)
    skill_score = min(1.0, skill_count / 10.0)
    project_score = min(1.0, len(extracted.get("projects") or []) / 2.0)
    experience_score = min(1.0, len(extracted.get("work_experience") or []) / 1.0)
    cert_score = 1.0 if len(extracted.get("certifications") or []) > 0 else 0.0

    section_scores = np.array(
        [has_contact, has_education, skill_score, project_score, experience_score, cert_score],
        dtype=np.float64,
    )
    section_weights = np.array([0.10, 0.20, 0.25, 0.20, 0.15, 0.10], dtype=np.float64)

    overall_score = float(np.round(np.dot(section_scores, section_weights) * 100.0, 1))
    return {
        "completeness_score": overall_score,
        "section_breakdown": {
            "Contact Info": int(round(has_contact * 100)),
            "Education": int(round(has_education * 100)),
            "Skills Depth": int(round(skill_score * 100)),
            "Projects": int(round(project_score * 100)),
            "Work Experience": int(round(experience_score * 100)),
            "Certifications": int(round(cert_score * 100)),
        },
    }


def process_resume_analysis(extracted: dict, file_meta: dict) -> dict:
    """Process Gemini's extracted JSON using Pandas and NumPy to produce dashboard data."""
    skills_df = _build_skills_dataframe(extracted)

    # Group categorized skills using Pandas
    skills_by_category: Dict[str, List[str]] = {}
    category_stats: List[dict] = []

    if not skills_df.empty:
        grouped = skills_df.groupby("category")["skill"].apply(list)
        counts = skills_df["category"].value_counts()
        total = int(len(skills_df))
        pcts = np.round((counts.values / total) * 100.0, 1)

        for cat, count, pct in zip(counts.index.tolist(), counts.values.tolist(), pcts.tolist()):
            skills_by_category[cat] = grouped[cat]
            category_stats.append(
                {
                    "category": cat,
                    "count": int(count),
                    "percentage": float(pct),
                }
            )

    # Clean, deduplicated display lists per section
    prog_langs = [
        normalize_skill(s)
        for s in (extracted.get("programming_languages") or [])
        if normalize_skill(s)
    ]
    tech_skills = [
        normalize_skill(s)
        for s in (extracted.get("technical_skills") or [])
        if normalize_skill(s)
    ]
    tools_tech = [
        normalize_skill(s)
        for s in (extracted.get("tools_and_technologies") or [])
        if normalize_skill(s)
    ]
    soft_skills = [
        normalize_skill(s)
        for s in (extracted.get("soft_skills") or [])
        if normalize_skill(s)
    ]

    recommended_roles = _evaluate_job_roles(extracted, skills_df)
    recommended_certs = _sanitize_certifications(extracted.get("recommended_certifications") or [])
    completeness = _compute_completeness_score(extracted, skills_df)

    top_role = recommended_roles[0]["job_title"] if recommended_roles else "N/A"
    top_match = recommended_roles[0]["match_percentage"] if recommended_roles else 0.0

    return {
        "candidate": {
            "name": (extracted.get("candidate_name") or "Candidate").strip() or "Candidate",
            "email": (extracted.get("email") or "").strip(),
            "phone": (extracted.get("phone") or "").strip(),
            "location": (extracted.get("location") or "").strip(),
            "summary": (extracted.get("professional_summary") or "").strip(),
            "education": extracted.get("education") or [],
            "projects": extracted.get("projects") or [],
            "work_experience": extracted.get("work_experience") or [],
            "certifications": extracted.get("certifications") or [],
        },
        "skills": {
            "programming_languages": list(dict.fromkeys(prog_langs)),
            "technical_skills": list(dict.fromkeys(tech_skills)),
            "tools_and_technologies": list(dict.fromkeys(tools_tech)),
            "soft_skills": list(dict.fromkeys(soft_skills)),
            "by_category": skills_by_category,
            "category_stats": category_stats,
            "total_skills": int(len(skills_df)),
        },
        "strengths": extracted.get("strengths") or [],
        "improvements": {
            "missing_skills": [
                normalize_skill(s)
                for s in (extracted.get("missing_skills") or [])
                if normalize_skill(s)
            ],
            "weak_sections": extracted.get("weak_sections") or [],
            "suggestions": extracted.get("improvement_suggestions") or [],
        },
        "recommended_roles": recommended_roles,
        "recommended_certifications": recommended_certs,
        "metrics": {
            "completeness_score": completeness["completeness_score"],
            "section_breakdown": completeness["section_breakdown"],
            "top_role": top_role,
            "top_match_percentage": top_match,
            "total_skills": int(len(skills_df)),
            "total_projects": len(extracted.get("projects") or []),
            "total_experience": len(extracted.get("work_experience") or []),
            "total_certifications": len(extracted.get("certifications") or []),
        },
        "file_meta": file_meta,
    }
