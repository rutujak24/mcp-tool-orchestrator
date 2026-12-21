from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from backend.chat_schema import ChatMessage
from backend.tooling import ToolSpec

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "do",
    "does", "for", "from", "get", "give", "have", "he", "her", "him", "his",
    "how", "i", "in", "is", "it", "its", "just", "me", "my", "no", "not",
    "of", "on", "or", "our", "out", "please", "she", "should", "show", "so",
    "some", "tell", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "to", "us", "was", "we", "were", "what", "when", "where",
    "which", "who", "will", "with", "would", "you", "your", "about", "all",
    "any", "into", "more", "most", "need", "now", "want", "yes",
}

# Maps common everyday terms to the 7 registered service names.
SERVICE_KEYWORDS: dict[str, set[str]] = {
    "gmail": {
        "gmail", "email", "mail", "inbox", "draft", "attachment",
        "thread", "label", "recipient", "sender", "trash", "contact",
        "people", "unread", "reply", "subject",
    },
    "googlecalendar": {
        "calendar", "meeting", "schedule", "event", "invite", "attendee",
        "slot", "availability", "available", "busy", "free", "reschedule",
        "today", "tomorrow", "week", "next", "acl", "recurring", "book",
    },
    "googledrive": {
        "drive", "file", "folder", "spreadsheet", "xlsx", "pdf", "csv",
        "upload", "download", "share", "permission", "shortcut", "copy",
        "delete", "trash", "document", "doc", "deck", "slides", "storage",
    },
    "slack": {
        "slack", "channel", "dm", "conversation", "post", "thread",
        "workspace", "chat", "message", "announcement",
    },
    "linear": {
        "linear", "ticket", "cycle", "sprint", "backlog", "roadmap",
        "project", "milestone", "status", "triage", "team", "assignee",
        "issue", "bug", "task", "document",
    },
    "github": {
        "github", "repo", "repository", "pr", "pull", "commit", "branch",
        "merge", "release", "tag", "gist", "workflow", "action", "job",
        "ci", "copilot", "dependabot", "advisory", "alert", "code",
        "issue", "star", "fork", "diff", "review", "notification", "org",
        "discussion",
    },
    "perplexity": {
        "perplexity", "web", "online", "internet", "research", "lookup",
        "latest", "news", "citation", "article", "external", "public",
    },
}

# Small set of read/search tools included when a query is vague or doesn't
# clearly point to one service.
FALLBACK_TOOLS = [
    "GMAIL_FETCH_EMAILS",
    "slack_list_conversations",
    "slack_search_messages",
    "GOOGLEDRIVE_FIND_FILE",
    "GOOGLECALENDAR_EVENTS_LIST",
    "linear_list_issues",
    "github_list_issues",
    "perplexity_search",
]

# Extra boost for everyday read/list tools inside each service so simple
# lookups always get the obvious tool without needing a search round-trip.
CORE_TOOLS: dict[str, list[str]] = {
    "gmail": [
        "GMAIL_FETCH_EMAILS",
        "GMAIL_LIST_THREADS",
        "GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID",
        "GMAIL_CREATE_EMAIL_DRAFT",
        "GMAIL_REPLY_TO_THREAD",
    ],
    "googlecalendar": [
        "GOOGLECALENDAR_GET_CURRENT_DATE_TIME",
        "GOOGLECALENDAR_EVENTS_LIST",
        "GOOGLECALENDAR_FIND_EVENT",
        "GOOGLECALENDAR_FIND_FREE_SLOTS",
        "GOOGLECALENDAR_CREATE_EVENT",
    ],
    "googledrive": [
        "GOOGLEDRIVE_FIND_FILE",
        "GOOGLEDRIVE_FIND_FOLDER",
        "GOOGLEDRIVE_DOWNLOAD_FILE",
        "GOOGLEDRIVE_CREATE_FILE_FROM_TEXT",
    ],
    "slack": [
        "slack_list_conversations",
        "slack_conversations_history",
        "slack_search_messages",
        "slack_send_message",
        "slack_list_users",
    ],
    "linear": [
        "linear_list_issues",
        "linear_get_issue",
        "linear_create_issue",
        "linear_list_projects",
        "linear_list_teams",
        "linear_list_users",
    ],
    "github": [
        "github_search_pull_requests",
        "github_search_repositories",
        "github_list_issues",
        "github_list_pull_requests",
        "github_search_issues",
        "github_search_code",
        "github_get_me",
    ],
    "perplexity": [
        "perplexity_search",
    ],
}

GREETING_WORDS = {
    "hi", "hello", "hey", "yo", "sup", "thanks", "thank", "bye", "goodbye",
    "morning", "afternoon", "evening", "good", "ok", "okay", "cool",
}

_INDEX_CACHE: ToolIndex | None = None


def tokenize(text: str) -> list[str]:
    """Split text into lowercase tokens, handling camelCase and snake_case."""
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    raw = re.findall(r"[a-zA-Z0-9]+", spaced.lower())
    tokens: list[str] = []
    for word in raw:
        if word in STOPWORDS or len(word) < 2:
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        tokens.append(word)
    return tokens


@dataclass
class _ToolDoc:
    name: str
    service: str
    description: str
    name_tokens: set[str]
    doc_counts: Counter[str]


class ToolIndex:
    """Lightweight in-memory keyword index over the registered mock tools."""

    def __init__(self, specs: dict[str, ToolSpec]) -> None:
        self.specs = specs
        self.docs: list[_ToolDoc] = []
        self.services: dict[str, list[str]] = {}
        doc_freq: Counter[str] = Counter()

        for name, spec in sorted(specs.items()):
            name_tokens = set(tokenize(name.replace("_", " ")))
            desc_tokens = tokenize(spec.description)
            svc_tokens = tokenize(spec.service)
            counts = Counter(desc_tokens)
            for tok in name_tokens:
                counts[tok] += 3
            for tok in svc_tokens:
                counts[tok] += 2
            self.docs.append(
                _ToolDoc(
                    name=name,
                    service=spec.service,
                    description=spec.description,
                    name_tokens=name_tokens,
                    doc_counts=counts,
                )
            )
            self.services.setdefault(spec.service, []).append(name)
            for tok in counts:
                doc_freq[tok] += 1

        total = max(len(self.docs), 1)
        self.idf = {
            tok: math.log((total + 1) / (freq + 1)) + 1.0
            for tok, freq in doc_freq.items()
        }

    def service_summary(self) -> str:
        lines = [
            f"- {svc} ({len(names)} tools)"
            for svc, names in sorted(self.services.items())
        ]
        return "\n".join(lines)

    def _score_doc(self, doc: _ToolDoc, query_tokens: Counter[str]) -> float:
        score = 0.0
        for tok, q_weight in query_tokens.items():
            tf = doc.doc_counts.get(tok, 0)
            if tf == 0:
                continue
            idf = self.idf.get(tok, 1.0)
            score += q_weight * idf * (1.0 + math.log(tf))
            if tok in doc.name_tokens:
                score += q_weight * idf * 0.75
        return score

    def _detect_services(self, tokens: set[str]) -> list[str]:
        scored: list[tuple[int, str]] = []
        for svc, keywords in SERVICE_KEYWORDS.items():
            hits = len(tokens & keywords)
            # Stronger weight if the exact service name appears.
            if svc in tokens:
                hits += 3
            if hits > 0:
                scored.append((hits, svc))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [svc for _, svc in scored]

    def search_tools(
        self,
        query: str,
        service: str | None = None,
        limit: int = 12,
    ) -> list[str]:
        """Return up to `limit` tool names matching `query` (optionally scoped to `service`)."""
        norm_service = service.strip().lower() if service else None
        if norm_service and norm_service not in self.services:
            norm_service = None

        query_counts = Counter(tokenize(query))
        candidates = [
            d for d in self.docs if norm_service is None or d.service == norm_service
        ]

        if not query_counts:
            if norm_service:
                core = [n for n in CORE_TOOLS.get(norm_service, []) if n in self.specs]
                rest = [d.name for d in candidates if d.name not in core]
                return (core + rest)[:limit]
            return [n for n in FALLBACK_TOOLS if n in self.specs][:limit]

        ranked: list[tuple[float, str]] = []
        for doc in candidates:
            s = self._score_doc(doc, query_counts)
            if s > 0:
                ranked.append((s, doc.name))
        ranked.sort(key=lambda item: (-item[0], item[1]))

        results = [name for _, name in ranked[:limit]]
        if not results and norm_service:
            core = [n for n in CORE_TOOLS.get(norm_service, []) if n in self.specs]
            rest = [d.name for d in candidates if d.name not in core]
            return (core + rest)[:limit]
        return results

    def select_initial_tools(
        self,
        messages: list[ChatMessage],
        limit: int = 10,
    ) -> list[str]:
        """Pick a small, balanced starting set of tools for this turn."""
        user_messages = [m.content for m in messages if m.role == "user" and m.content.strip()]
        if not user_messages:
            return []

        latest = user_messages[-1]
        latest_raw_words = re.findall(r"[a-zA-Z]+", latest.lower())
        if latest_raw_words and len(latest_raw_words) <= 4 and all(w in GREETING_WORDS for w in latest_raw_words):
            return []

        # Include a bit of the previous user turn so short follow-ups ("send it",
        # "yes, that one") keep the right service loaded.
        query_counts: Counter[str] = Counter()
        for tok in tokenize(latest):
            query_counts[tok] += 2
        if len(user_messages) >= 2 and len(latest_raw_words) <= 10:
            search_text = f"{latest} {user_messages[-2]}"
            for tok in tokenize(user_messages[-2]):
                query_counts[tok] += 1
        else:
            search_text = latest

        matched_services = self._detect_services(set(query_counts))
        selected: list[str] = []
        seen: set[str] = set()

        def add(name: str) -> None:
            if name in self.specs and name not in seen and len(selected) < limit:
                selected.append(name)
                seen.add(name)

        if matched_services:
            # Cap matched services at 3 so each gets meaningful coverage within `limit`.
            active_services = matched_services[:3]
            per_service = max(3, limit // len(active_services))

            # First reserve the top core read/action tools for every matched service
            # (so e.g. GOOGLEDRIVE_FIND_FILE or GMAIL_FETCH_EMAILS is always present).
            for svc in active_services:
                for name in CORE_TOOLS.get(svc, [])[:2]:
                    add(name)

            # Then fill each service's remaining share with keyword-ranked matches.
            for svc in active_services:
                added_for_svc = sum(1 for n in selected if self.specs[n].service == svc)
                if added_for_svc >= per_service:
                    continue
                for name in self.search_tools(search_text, service=svc, limit=per_service + 2):
                    if added_for_svc >= per_service:
                        break
                    if name not in seen:
                        add(name)
                        added_for_svc += 1

        # Top up with best global keyword matches so cross-service phrasing still lands.
        if len(selected) < limit:
            for name in self.search_tools(search_text, limit=limit - len(selected)):
                add(name)

        # If nothing clearly matched, load one small starter read tool per service.
        if not matched_services:
            for name in FALLBACK_TOOLS:
                add(name)

        return selected


def get_tool_index() -> ToolIndex:
    global _INDEX_CACHE
    if _INDEX_CACHE is None:
        from backend.main import get_all_tool_specs

        _INDEX_CACHE = ToolIndex(get_all_tool_specs())
    return _INDEX_CACHE
