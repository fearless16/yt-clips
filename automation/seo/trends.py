"""
trends.py — Hybrid trend intelligence for Indian cricket Shorts.

Sources (live when available):
  1) Google Trends RSS (geo=IN)
  2) YouTube suggest API (ds=yt)
  3) Competitor channel query signals (title tokens from search RSS)
  4) Cricbuzz live scores (web scraping)
  5) [NEW] YouTube Data API / channel search for your own live stream URL
"""
import re
import threading
import urllib.parse
from functools import lru_cache
from typing import Dict, List
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from bs4 import BeautifulSoup

from utils.logger import get_logger
from utils.resilience import CircuitBreaker
from automation.seo.cricket_context import (
    correct_cricket_spelling,
    find_canonical_entities,
)
from automation._cache import TTLCache

log = get_logger("trends")

# Circuit breakers for external APIs
_cricbuzz_breaker = CircuitBreaker(failure_threshold=3, recovery_timeout=60.0)
_http_local = threading.local()

# External YouTube signals must refresh in long-running workers. functools
# lru_cache made them effectively immortal for the process lifetime, defeating
# the outer 5-minute trend cache after its first refresh.
_YT_SUGGEST_CACHE = TTLCache(maxsize=128, ttl=600)


def _session() -> requests.Session:
    existing = getattr(_http_local, "session", None)
    if existing is not None:
        return existing
    s = requests.Session()
    retries = Retry(total=2, backoff_factor=1.0, status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retries, pool_connections=4, pool_maxsize=8)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/131 Safari/537.36"
        )
    })
    _http_local.session = s
    return s


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def parse_cricbuzz_search_results(html: str) -> str:
    """Return the first real Cricbuzz scorecard URL from DuckDuckGo HTML."""
    soup = BeautifulSoup(html or "", "html.parser")
    for anchor in soup.select("a.result__a"):
        href = str(anchor.get("href") or "")
        if href.startswith("//"):
            href = "https:" + href
        parsed = urllib.parse.urlparse(href)
        target = urllib.parse.parse_qs(parsed.query).get("uddg", [href])[0]
        target = urllib.parse.unquote(target)
        target_url = urllib.parse.urlparse(target)
        host = (target_url.hostname or "").casefold()
        if (
            (host == "cricbuzz.com" or host.endswith(".cricbuzz.com"))
            and "live-cricket-scorecard" in target_url.path
        ):
            return target
    return ""


def parse_cricbuzz_match_page(html: str) -> Dict[str, List[str]]:
    """Parse a specific Cricbuzz scorecard into rich, source-safe match facts."""
    raw = html or ""
    normalized = raw.replace(r'\"', '"')
    soup = BeautifulSoup(raw, "html.parser")
    facts = []

    def add_fact(label: str, value: str) -> None:
        value = _clean(value)
        if not value:
            return
        fact = f"{label}: {value}" if label else value
        if fact not in facts:
            facts.append(fact)

    title_tag = soup.find("h1")
    if title_tag:
        title = _clean(title_tag.get_text(" ", strip=True))
        title = re.sub(r"\s+-\s+Scorecard.*$", "", title, flags=re.I)
        add_fact("", title)

    # Cricbuzz embeds matchInfo-style JSON in the page. Pull only fields that are
    # specific to this scorecard; no generic live-score page data is accepted.
    field_map = (
        ("seriesName", "Series"),
        ("matchDesc", "Match description"),
        ("matchDescription", "Match description"),
        ("matchFormat", "Format"),
        ("status", ""),
    )
    for key, label in field_map:
        match = re.search(rf'"{key}"\s*:\s*"([^"\\]+)', normalized)
        if match:
            add_fact(label, match.group(1))

    ground = re.search(r'"ground"\s*:\s*"([^"\\]+)', normalized)
    city = re.search(r'"city"\s*:\s*"([^"\\]+)', normalized)
    if ground or city:
        venue_parts = []
        if ground:
            venue_parts.append(_clean(ground.group(1)))
        if city:
            city_text = _clean(city.group(1))
            if city_text and city_text not in venue_parts:
                venue_parts.append(city_text)
        add_fact("Venue", ", ".join(venue_parts))

    # Useful innings summaries where present in the embedded scorecard JSON.
    # Keep the parser conservative: include only complete team/score/wicket/over rows.
    innings_seen = set()
    score_pattern = re.compile(
        r'"batTeamName"\s*:\s*"([^"\\]+)".*?'
        r'"score"\s*:\s*(\d+).*?'
        r'"wickets"\s*:\s*(\d+).*?'
        r'"overs"\s*:\s*([0-9.]+)',
        re.DOTALL,
    )
    for team, score, wickets, overs in score_pattern.findall(normalized):
        row = f"{_clean(team)} {score}/{wickets} ({overs} overs)"
        marker = row.casefold()
        if marker not in innings_seen:
            innings_seen.add(marker)
            add_fact("Score", row)
        if len(innings_seen) >= 4:
            break

    players = []
    seen = set()
    for key in ("batName", "bowlName"):
        for name in re.findall(rf'"{key}"\s*:\s*"([^"\\]+)', normalized):
            clean_name = _clean(name).removesuffix(" (c)").removesuffix(" (wk)")
            marker = clean_name.casefold()
            if clean_name and marker not in seen:
                seen.add(marker)
                players.append(clean_name)
    return {"facts": facts[:20], "player_names": players}


@lru_cache(maxsize=128)
def _find_cricbuzz_scorecard_url(query: str) -> str:
    search = f"site:cricbuzz.com/live-cricket-scorecard {query}"
    params = urllib.parse.urlencode({"q": search})
    response = _session().get(
        f"https://html.duckduckgo.com/html/?{params}", timeout=10
    )
    if response.status_code != 200:
        return ""
    return parse_cricbuzz_search_results(response.text)


def _fetch_cricbuzz_match(query: str) -> Dict:
    url = _find_cricbuzz_scorecard_url(query)
    if not url:
        return {"facts": [], "player_names": [], "source_url": ""}
    response = _session().get(url, timeout=10)
    if response.status_code != 200:
        return {"facts": [], "player_names": [], "source_url": ""}
    parsed = parse_cricbuzz_match_page(response.text)
    return {**parsed, "source_url": url}


def fetch_youtube_suggestions(seed_query: str = "cricket live") -> List[str]:
    """Fetch YouTube autocomplete suggestions with a bounded TTL cache."""
    cache_key = str(seed_query or "cricket live").strip().casefold()
    cached = _YT_SUGGEST_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)
    results = []
    base_queries = [
        f"{seed_query}",
        f"{seed_query} cricket",
        f"{seed_query} ipl",
    ]
    for query in base_queries:
        try:
            params = urllib.parse.urlencode({"client": "firefox", "ds": "yt", "q": query})
            resp = _session().get(f"https://suggestqueries.google.com/complete/search?{params}", timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                suggestions = data[1] if len(data) > 1 else []
                for s in suggestions:
                    term = s[0] if isinstance(s, list) else s
                    if term not in results:
                        results.append(term)
        except Exception:
            continue
    final = results[:30]
    _YT_SUGGEST_CACHE.set(cache_key, list(final))
    return final


def fetch_verified_match_context(query: str) -> Dict:
    """Fetch query-specific match facts and retain their source URL.

    This deliberately does not use the generic live-scores page: a random live
    match must never become evidence for an unrelated archived clip.
    """
    if not query.strip() or not _cricbuzz_breaker.allow_request():
        return {"facts": [], "player_names": [], "source_url": ""}
    try:
        match = _fetch_cricbuzz_match(query)
        if not match["facts"]:
            _cricbuzz_breaker.record_failure()
            return match
        _cricbuzz_breaker.record_success()
        return match
    except Exception as exc:
        log.warning("Verified match context error: %s", exc)
        _cricbuzz_breaker.record_failure()
        return {"facts": [], "player_names": [], "source_url": ""}


def _research_query(video_title: str, video_description: str, transcript: str) -> str:
    """Build a compact match lookup from all local source evidence."""
    clip_text = correct_cricket_spelling(transcript or "")
    clip_entities = find_canonical_entities(clip_text)
    combined = correct_cricket_spelling(" ".join((
        video_title or "", video_description or "", transcript or ""
    )))
    combined_entities = find_canonical_entities(combined)
    teams = list(clip_entities["teams"])
    if len(teams) < 2:
        teams.extend(team for team in combined_entities["teams"] if team not in teams)
    entities = {
        "teams": teams,
        "players": clip_entities["players"] or combined_entities["players"],
    }
    entity_text = " ".join(entities["teams"] + entities["players"][:2])
    format_terms = [
        term for term in ("Test", "ODI", "T20", "IPL", "World Cup", "series")
        if re.search(r"\b" + re.escape(term) + r"\b", combined, re.I)
    ]
    title = re.sub(r"\s+", " ", correct_cricket_spelling(video_title)).strip()
    parts = (
        [entity_text, " ".join(format_terms), "cricket"]
        if entity_text
        else [title, " ".join(format_terms)]
    )
    return re.sub(r"\s+", " ", " ".join(part for part in parts if part)).strip()[:240]
