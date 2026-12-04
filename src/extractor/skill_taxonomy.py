"""Canonical skill taxonomy, synonym normalization, and boundary-safe text matching."""

from __future__ import annotations

import re
from typing import Literal

SKILL_SYNONYMS: dict[str, str] = {
    # Programming languages
    "python": "Python",
    "py": "Python",
    "javascript": "JavaScript",
    "ecmascript": "JavaScript",
    "js": "JavaScript",
    "typescript": "TypeScript",
    "ts": "TypeScript",
    "java": "Java",
    "c++": "C++",
    "cpp": "C++",
    "c#": "C#",
    "csharp": "C#",
    "c": "C",
    "golang": "Go",
    "go": "Go",
    "rust": "Rust",
    "php": "PHP",
    "ruby": "Ruby",
    "kotlin": "Kotlin",
    "swift": "Swift",
    "scala": "Scala",
    "r": "R",
    "sql": "SQL",
    "t-sql": "SQL",
    "tsql": "SQL",
    "pl/sql": "SQL",
    "plsql": "SQL",
    "bash": "Bash",
    "shell scripting": "Bash",
    # Frontend & Web Frameworks
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "next.js": "Next.js",
    "nextjs": "Next.js",
    "vue": "Vue.js",
    "vuejs": "Vue.js",
    "vue.js": "Vue.js",
    "nuxt.js": "Nuxt.js",
    "nuxtjs": "Nuxt.js",
    "angular": "Angular",
    "angularjs": "Angular",
    "html": "HTML",
    "html5": "HTML",
    "css": "CSS",
    "css3": "CSS",
    "tailwind": "Tailwind CSS",
    "tailwindcss": "Tailwind CSS",
    "tailwind css": "Tailwind CSS",
    "streamlit": "Streamlit",
    # Backend & APIs
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "express": "Express.js",
    "expressjs": "Express.js",
    "express.js": "Express.js",
    "nestjs": "NestJS",
    "nest.js": "NestJS",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "spring": "Spring Boot",
    "spring boot": "Spring Boot",
    "springboot": "Spring Boot",
    ".net": ".NET",
    "dotnet": ".NET",
    "asp.net": ".NET",
    "asp.net core": ".NET",
    "graphql": "GraphQL",
    "rest api": "REST API",
    "restful api": "REST API",
    "restful": "REST API",
    "grpc": "gRPC",
    "microservices": "Microservices",
    # Databases & Search
    "postgresql": "PostgreSQL",
    "postgres": "PostgreSQL",
    "mysql": "MySQL",
    "sql server": "SQL Server",
    "mssql": "SQL Server",
    "microsoft sql server": "SQL Server",
    "oracle": "Oracle",
    "sqlite": "SQLite",
    "mongodb": "MongoDB",
    "mongo": "MongoDB",
    "redis": "Redis",
    "elasticsearch": "Elasticsearch",
    "elastic search": "Elasticsearch",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "google bigquery": "BigQuery",
    "clickhouse": "ClickHouse",
    # Data Science, ML & AI
    "machine learning": "Machine Learning",
    "ml": "Machine Learning",
    "deep learning": "Deep Learning",
    "dl": "Deep Learning",
    "nlp": "NLP",
    "natural language processing": "NLP",
    "computer vision": "Computer Vision",
    "llm": "LLM",
    "llms": "LLM",
    "large language model": "LLM",
    "large language models": "LLM",
    "rag": "RAG",
    "retrieval augmented generation": "RAG",
    "retrieval-augmented generation": "RAG",
    "generative ai": "Generative AI",
    "genai": "Generative AI",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "pytorch": "PyTorch",
    "torch": "PyTorch",
    "tensorflow": "TensorFlow",
    "tf": "TensorFlow",
    "keras": "Keras",
    "xgboost": "XGBoost",
    "xgb": "XGBoost",
    "lightgbm": "LightGBM",
    "lgbm": "LightGBM",
    "catboost": "CatBoost",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "scipy": "SciPy",
    "matplotlib": "Matplotlib",
    "seaborn": "Seaborn",
    "shap": "SHAP",
    "hugging face": "Hugging Face",
    "huggingface": "Hugging Face",
    "transformers": "Hugging Face",
    "langchain": "LangChain",
    "llamaindex": "LlamaIndex",
    "openai api": "OpenAI API",
    "apache spark": "Apache Spark",
    "pyspark": "Apache Spark",
    "spark": "Apache Spark",
    "apache kafka": "Apache Kafka",
    "kafka": "Apache Kafka",
    "apache airflow": "Apache Airflow",
    "airflow": "Apache Airflow",
    "dbt": "dbt",
    "mlflow": "MLflow",
    "tableau": "Tableau",
    "power bi": "Power BI",
    "powerbi": "Power BI",
    "excel": "Excel",
    "microsoft excel": "Excel",
    "etl": "ETL",
    # Cloud, DevOps & Infrastructure
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "k8s": "Kubernetes",
    "terraform": "Terraform",
    "ansible": "Ansible",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "github actions": "GitHub Actions",
    "jenkins": "Jenkins",
    "git": "Git",
    "linux": "Linux",
    "ubuntu": "Linux",
    "nginx": "Nginx",
    # Product, Business & Soft Skills / Languages
    "agile": "Agile",
    "scrum": "Scrum",
    "jira": "Jira",
    "figma": "Figma",
    "product management": "Product Management",
    "project management": "Project Management",
    "business analysis": "Business Analysis",
    "data analysis": "Data Analysis",
    "data visualization": "Data Visualization",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
    "communication": "Communication",
    "teamwork": "Teamwork",
    "leadership": "Leadership",
    "problem solving": "Problem Solving",
    "problem-solving": "Problem Solving",
    "english": "English",
    "ielts": "IELTS",
    "toeic": "TOEIC",
}

CANONICAL_SKILLS: list[str] = sorted(set(SKILL_SYNONYMS.values()))

_TOOL_FRAMEWORK_SKILLS = {
    "React",
    "Next.js",
    "Vue.js",
    "Nuxt.js",
    "Angular",
    "Tailwind CSS",
    "Streamlit",
    "Node.js",
    "Express.js",
    "NestJS",
    "FastAPI",
    "Django",
    "Flask",
    "Spring Boot",
    ".NET",
    "PostgreSQL",
    "MySQL",
    "SQL Server",
    "Oracle",
    "SQLite",
    "MongoDB",
    "Redis",
    "Elasticsearch",
    "Snowflake",
    "BigQuery",
    "ClickHouse",
    "Scikit-learn",
    "PyTorch",
    "TensorFlow",
    "Keras",
    "XGBoost",
    "LightGBM",
    "CatBoost",
    "Pandas",
    "NumPy",
    "SciPy",
    "Matplotlib",
    "Seaborn",
    "SHAP",
    "Hugging Face",
    "LangChain",
    "LlamaIndex",
    "OpenAI API",
    "Apache Spark",
    "Apache Kafka",
    "Apache Airflow",
    "dbt",
    "MLflow",
    "Tableau",
    "Power BI",
    "Excel",
    "Docker",
    "Kubernetes",
    "Terraform",
    "Ansible",
    "GitHub Actions",
    "Jenkins",
    "Git",
    "Linux",
    "Nginx",
    "Jira",
    "Figma",
}

_LANGUAGE_SKILLS = {"English", "IELTS", "TOEIC"}
_SOFT_SKILLS = {"Communication", "Teamwork", "Leadership", "Problem Solving"}

# Short aliases that are common English words or abbreviations when lowercase
_CASE_SENSITIVE_ALIASES = {"c", "r", "go", "py", "js", "ts", "ml", "dl", "tf"}


def normalize_skill_name(name: str) -> str:
    """Map a skill variant to its canonical taxonomy name when known."""
    cleaned = " ".join(name.strip().split())
    if not cleaned:
        return cleaned
    return SKILL_SYNONYMS.get(cleaned.lower(), cleaned)


def infer_skill_category(
    canonical_name: str,
) -> Literal["hard_skill", "tool_framework", "language", "soft_skill"]:
    """Infer SkillItem.category for a canonical skill name."""
    if canonical_name in _LANGUAGE_SKILLS:
        return "language"
    if canonical_name in _SOFT_SKILLS:
        return "soft_skill"
    if canonical_name in _TOOL_FRAMEWORK_SKILLS:
        return "tool_framework"
    return "hard_skill"


def _build_skill_patterns() -> list[tuple[str, re.Pattern[str]]]:
    """Compile boundary-aware patterns ordered longest-first to avoid partial shadowing."""
    pairs: list[tuple[str, re.Pattern[str]]] = []
    # Sort aliases longest-first so e.g. C++ matches before C, React.js before React
    sorted_aliases = sorted(SKILL_SYNONYMS.keys(), key=len, reverse=True)

    for alias in sorted_aliases:
        canonical = SKILL_SYNONYMS[alias]
        escaped = re.escape(alias)

        if alias in _CASE_SENSITIVE_ALIASES:
            # Require uppercase token and exclude common non-skill pairings like R&D, C-level
            upper_escaped = re.escape(alias.upper() if len(alias) <= 2 else alias.title())
            if alias in {"c", "r"}:
                pattern = re.compile(
                    rf"(?<![A-Za-z0-9_+#./&\-]){upper_escaped}(?![A-Za-z0-9_+#/&\-]|\.[A-Za-z0-9_])"
                )
            else:
                pattern = re.compile(
                    rf"(?<![A-Za-z0-9_+#.]){upper_escaped}(?![A-Za-z0-9_+#]|\.[A-Za-z0-9_])"
                )
        else:
            pattern = re.compile(
                rf"(?<![A-Za-z0-9_+#.]){escaped}(?![A-Za-z0-9_+#]|\.[A-Za-z0-9_])",
                re.IGNORECASE,
            )
        pairs.append((canonical, pattern))

    return pairs


_COMPILED_SKILL_PATTERNS = _build_skill_patterns()


def find_skills_in_text(text: str) -> list[tuple[str, str]]:
    """Scan text for canonical skills using boundary-safe regexes.

    Returns:
        List of unique `(canonical_skill_name, evidence_line)` pairs in appearance order.
    """
    if not text.strip():
        return []

    found: list[tuple[str, str]] = []
    seen_lower: set[str] = set()

    for raw_line in text.splitlines():
        line = " ".join(raw_line.strip().split())
        if not line:
            continue
        for canonical, pattern in _COMPILED_SKILL_PATTERNS:
            key = canonical.lower()
            if key in seen_lower:
                continue
            if pattern.search(line):
                seen_lower.add(key)
                found.append((canonical, line))

    return found
