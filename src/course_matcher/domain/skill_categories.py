"""
RM-1 fix: the taxonomy has never had any notion of skill *category* --
`other_skills` is just every other skill on a role, flat, with nothing to
tell "genuinely related infra tooling" apart from "an unrelated AI-product
name that happens to share a role with this skill". That's the design-level
root cause behind E-1 (embedding query pollution) and M-1 (keyword
denominator dilution): a Docker node on an "AI Alignment Engineer" role
gets "Anthropic Claude API, OpenAI API, Prompt Engineering..." folded into
its context/keyword signal with equal weight to actually-related siblings
like "Kubernetes" or "Linux", because nothing in the data model
distinguishes them.

This module provides a lightweight, dependency-free heuristic classifier
so that distinction exists *today*, without requiring a taxonomy-wide
re-annotation project before the E-1/M-1 fixes can land. It is
deliberately a fallback, not the final word: `TaxonomyNodeIn.skill_category`
(see domain/models.py) lets a real taxonomy source override this per-skill
via an explicit column, and this heuristic is only consulted when that
field is absent.

The categories are coarse on purpose -- the goal is only to separate
"same domain, useful disambiguating context" from "different domain,
noise", not to build a general skill taxonomy.
"""
from __future__ import annotations

# Ordered: first matching category wins, so more specific / higher-signal
# categories should come before broad catch-alls.
_CATEGORY_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    (
        "ai_product",
        (
            "claude", "anthropic", "openai", "gpt", "chatgpt", "gemini", "bard",
            "copilot", "llm", "large language model", "prompt engineering",
            "prompt design", "hugging face", "huggingface", "langchain",
            "llamaindex", "midjourney", "stable diffusion", "dall-e", "dalle",
            "generative ai", "genai", "guardrails for ai", "vertex ai",
            "azure openai", "bedrock", "rag ", "retrieval augmented",
        ),
    ),
    (
        "data_ml",
        (
            "machine learning", "deep learning", "tensorflow", "pytorch",
            "scikit", "pandas", "numpy", "data science", "mlops",
            "feature store", "spark", "hadoop", "airflow", "dbt",
            "data engineering", "etl", "data warehouse", "snowflake",
            "redshift", "bigquery",
        ),
    ),
    (
        "cloud_platform",
        (
            "aws", "amazon web services", "azure", "google cloud", "gcp",
            "ibm cloud", "oracle cloud", "cloud pub/sub", "s3", "ec2",
            "lambda", "cloudformation",
        ),
    ),
    (
        "infra_tooling",
        (
            "docker", "kubernetes", "k8s", "linux", "git", "ci/cd", "jenkins",
            "circleci", "terraform", "ansible", "puppet", "chef", "nginx",
            "helm", "prometheus", "grafana", "devops", "container",
        ),
    ),
    (
        "networking_protocols",
        (
            "http/", "tcp/ip", "tcp", "udp", "dns", "vpn", "ssl", "tls",
            "networking", "load balanc", "rest api", "grpc", "websocket",
            "saml", "oauth",
        ),
    ),
    (
        "security",
        (
            "security", "penetration testing", "pentest", "vulnerability",
            "cryptograph", "iam", "identity", "compliance", "siem",
        ),
    ),
    (
        "enterprise_platform",
        (
            "sap ", "salesforce", "workday", "servicenow", "oracle ebs",
            "peoplesoft", "dynamics 365",
        ),
    ),
    (
        "language",
        (
            "python", "java", "c#", "c++", "c/c++", "javascript", "typescript",
            "golang", " go ", "rust", "kotlin", "swift", "ruby", "php",
            "scala", "perl", "sql",
        ),
    ),
    (
        "framework",
        (
            "react", "angular", "vue", "node.js", "express", "django",
            "flask", "spring", ".net", "asp.net", "fastapi", "web3",
        ),
    ),
]


def categorize_skill(skill_name: str) -> str:
    """Best-effort category for a skill name. Falls back to "other" when
    nothing matches -- callers treat "other" as "no reliable category
    signal", not as its own domain, so two "other" skills are not treated
    as related just because they share the label."""
    if not skill_name:
        return "other"
    normalized = f" {skill_name.strip().lower()} "
    for category, keywords in _CATEGORY_KEYWORDS:
        if any(kw in normalized for kw in keywords):
            return category
    return "other"
