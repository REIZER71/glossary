"""CoreApp (coreapp.ai) course import.

CoreApp has no public OAuth API and renders client-side. Access is gained by
logging in as the user: this module drives a headless browser (Playwright) to
fill the Blueprint "course-auth" modal, captures the HttpOnly ``token`` cookie,
then sniffs the course's own JSON API responses and normalizes the structure —
cleaning lesson HTML the same way the Stepik importer does.

Architecture (mirrors ``services/stepik.py`` so the two import paths look alike):

    CoreappParser.run_parsing()          # orchestration
        ├── _init_browser()              # launch headless chromium
        ├── authenticate()               # course-auth modal → `token` cookie
        ├── fetch_course_data()          # sniff API JSON → course tree
        └── _cleanup()                   # always tear the browser down

``run_parsing`` returns the same normalized ``{title, sections:[{lessons:[{
steps:[{raw_html}]}]}]}`` tree that ``importer``/``stepik`` produce, so
``import_course_from_coreapp`` can persist it with the shared loop below.

Platform-specific bits that may need adjustment if CoreApp changes:
  * Login selectors — class constants on ``CoreappParser`` (anchored to the
    stable ``bp5-tab-panel_payment-with-auth_*`` ids, NOT styled-component hashes).
  * Course-JSON shape — ``_extract_course_tree`` / ``_find_course_node`` search
    for a module→lesson tree heuristically; tighten once the real endpoint shape
    is known. On miss, ``fetch_course_data`` raises with the captured API URLs.
"""
from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime, timezone
from typing import Any, Optional

import httpx
from sqlalchemy.orm import Session

from app.config import settings
from app.models import Course, Lesson, Section, Step
from app.schemas import CoreappParsingRequest
from app.services.fts import reindex_all_for_course
from app.services.parser import clean_html

# Pretend to be a browser so CoreApp serves the full SSR HTML with the state blob.
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
_HEADERS = {"User-Agent": _USER_AGENT, "Accept": "application/json"}

# window.__PRELOADED_STATE__ = {...}</script>
# Semicolon may be missing, and there may be whitespace.
_STATE_RE = re.compile(r"window\.__PRELOADED_STATE__\s*=\s*({.*?})\s*</script>", re.DOTALL)

# CoreApp v2 REST API base (discovered from network logs on the player page).
_V2_BASE = "https://v2.coreapp.ai"


def _extract_course_id_from_url(url: str) -> Optional[str]:
    """Pull the hex course ID out of a CoreApp player or course URL.

    Handles patterns like:
      ``/app/player/course/{id}``
      ``/app/courses/{id}``
      ``/course/{id}``
    """
    m = re.search(r"/(?:player/course|courses?)/([a-f0-9]{10,})", url)
    return m.group(1) if m else None


def _fetch_v2_endpoint(url: str, token: str, referer: str) -> Any:
    """Synchronous helper: GET a v2.coreapp.ai endpoint with the session token.

    Called via ``asyncio.to_thread`` so it doesn't block the event loop.
    Returns the parsed JSON body or raises on HTTP/network error.
    """
    cookies = {"token": token}
    headers = {
        **_HEADERS,
        "Origin": "https://coreapp.ai",
        "Referer": referer,
    }
    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        resp = client.get(url, cookies=cookies, headers=headers)
        resp.raise_for_status()
        return resp.json()


def _fetch_v2_endpoint_cookies(url: str, cookie_jar: dict, referer: str) -> Any:
    """Like ``_fetch_v2_endpoint`` but uses the full Playwright cookie jar.

    After the browser navigates to the course page, ``context.cookies()``
    contains cookies for *all* domains including ``v2.coreapp.ai``.  Passing
    the full jar means the v2 subdomain receives its own session cookies, not
    just the ``coreapp.ai`` token.

    Called via ``asyncio.to_thread`` so it doesn't block the event loop.
    """
    headers = {
        **_HEADERS,
        "Origin": "https://coreapp.ai",
        "Referer": referer,
    }
    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        resp = client.get(url, cookies=cookie_jar, headers=headers)
        resp.raise_for_status()
        return resp.json()


def _try_extract_tree(data: Any) -> Optional[dict]:
    """Try to build an importer tree from *any* CoreApp API shape.

    Returns ``None`` (never raises) so callers can try the next candidate.
    Handles:
    * Old ``__PRELOADED_STATE__`` shape (via ``_extract_course_tree``)
    * v2 ``course-plan/available`` — returns a bare list of module-dicts
    * v2 dicts with ``courseTree``, ``plan``, ``data``, ``result`` keys
    * Generic dict with recognisable module keys
    """
    if data is None:
        return None
    try:
        # Unwrap v2 envelope: {"error": null, "payload": ...}
        if isinstance(data, dict) and "payload" in data:
            data = data.get("payload")
            
        if data is None:
            return None

        if isinstance(data, list) and data and isinstance(data[0], dict):
            tree = _extract_tree_from_module_list(data)
            if tree and tree["sections"]:
                return tree

        if not isinstance(data, dict):
            return None

        # Shape SSR v2: CoreApp student player bakes the tree into state.course.course
        # using a linear 'elementsList' of {type: 'module'|'lesson'} and a dict of modules.
        course_data = data.get("course", {}).get("course")
        if isinstance(course_data, dict) and "elementsList" in course_data:
            elementsList = course_data.get("elementsList", [])
            modules = course_data.get("modules", {})
            pubs = data.get("course", {}).get("publications", {})
            
            lesson_to_name = {}
            lesson_to_pubnum = {}
            for pub in pubs.values():
                if isinstance(pub, dict) and "lessonId" in pub:
                    lid = pub["lessonId"]
                    try:
                        name = pub.get("content", {}).get("lesson", {})[lid].get("content", {}).get("name", "")
                        if name:
                            lesson_to_name[lid] = name
                        if "number" in pub:
                            lesson_to_pubnum[lid] = pub["number"]
                    except Exception:  # noqa: BLE001
                        pass
                        
            sections_out = []
            cur_sec = None
            for elem in elementsList:
                if not isinstance(elem, dict):
                    continue
                etype = elem.get("type")
                eid = str(elem.get("id", ""))
                if not eid:
                    continue
                    
                if etype == "module":
                    mod_data = modules.get(eid, {})
                    mod_name = mod_data.get("name") or f"Модуль {len(sections_out) + 1}"
                    cur_sec = {"title": mod_name, "position": len(sections_out) + 1, "lessons": []}
                    sections_out.append(cur_sec)
                    
                    # Parse lessons INSIDE the module!
                    for lid in mod_data.get("lessonsIds", []):
                        pubnum = lesson_to_pubnum.get(lid, "")
                        full_id = f"{lid}/{pubnum}" if pubnum else lid
                        cur_sec["lessons"].append({
                            "title": lesson_to_name.get(lid) or f"Урок {len(cur_sec['lessons']) + 1}",
                            "coreapp_id": full_id,
                            "position": len(cur_sec["lessons"]) + 1,
                            "steps": []
                        })
                elif etype == "lesson":
                    if cur_sec is None:
                        cur_sec = {"title": "Введение", "position": 1, "lessons": []}
                        sections_out.append(cur_sec)
                    pubnum = lesson_to_pubnum.get(eid, "")
                    full_id = f"{eid}/{pubnum}" if pubnum else eid
                    cur_sec["lessons"].append({
                        "title": lesson_to_name.get(eid) or f"Урок {len(cur_sec['lessons']) + 1}",
                        "coreapp_id": full_id,
                        "position": len(cur_sec["lessons"]) + 1,
                        "steps": []
                    })
                    
            if sections_out:
                return {"title": course_data.get("name", "Курс CoreApp"), "sections": sections_out}

        # Shape B: wrapped list {"courseTree": [...], "plan": [...], "coursePlans": [...], ...}
        for key in ("courseTree", "plan", "coursePlans", "course_tree", "tree", "data", "result"):
            val = data.get(key)
            if isinstance(val, list) and val and isinstance(val[0], dict):
                tree = _extract_tree_from_module_list(val)
                if tree and tree["sections"]:
                    return tree
            elif isinstance(val, dict):
                inner = _try_extract_tree(val)
                if inner:
                    return inner

        # Shape C: original __PRELOADED_STATE__ heuristic
        return _extract_course_tree(data)

    except Exception:  # noqa: BLE001
        return None


def _extract_tree_from_module_list(modules: list) -> Optional[dict]:
    """Build the importer tree from a flat list of module-dicts.

    Works for CoreApp v2 ``course-plan/available`` which typically returns::

        [
          {"id": "...", "title": "Module 1",
           "lessons": [{"id": "...", "title": "Lesson 1", "blocks": {...}}]},
          ...
        ]
    """
    if not modules:
        return None
    sections_out: list[dict] = []
    for s_idx, module in enumerate(modules):
        if not isinstance(module, dict):
            continue
        raw_lessons: list = []
        for lk in _LESSON_KEYS:
            val = module.get(lk)
            if isinstance(val, list):
                raw_lessons = val
                break
        lessons_out: list[dict] = []
        for l_idx, lesson in enumerate(raw_lessons):
            if not isinstance(lesson, dict):
                continue
            steps_out: list[dict] = []
            blocks = lesson.get("blocks") or lesson.get("content")
            if blocks:
                text = _blocks_to_text(blocks)
                if text:
                    steps_out.append({"position": 1, "raw_html": text})
            lessons_out.append({
                "title": lesson.get("title") or lesson.get("name") or f"Урок {l_idx + 1}",
                "coreapp_id": str(
                    lesson.get("id") or lesson.get("uuid") or lesson.get("slug") or ""
                ),
                "position": lesson.get("position", l_idx + 1),
                "steps": steps_out,
            })
        if lessons_out:
            sections_out.append({
                "title": module.get("title") or module.get("name") or f"Модуль {s_idx + 1}",
                "position": module.get("position", s_idx + 1),
                "lessons": lessons_out,
            })
    if not sections_out:
        return None
    course_title = (
        modules[0].get("courseTitle") or modules[0].get("course_title") or "Курс CoreApp"
    )
    return {"title": course_title, "sections": sections_out}


class CoreAppNotConfigured(RuntimeError):
    """Raised when no credentials/token are available for CoreApp."""


class CoreAppAuthError(RuntimeError):
    """Raised when login fails (bad credentials, selector/timeout, captcha)."""


class CoreAppParsingError(RuntimeError):
    """Raised when the course structure can't be read or the browser can't start."""


# --------------------------------------------------------------------------- #
# Cookie-token path (used for fast per-lesson text fetches once authenticated)
# --------------------------------------------------------------------------- #
def _token(override: Optional[str] = None) -> str:
    tok = (override or settings.coreapp_token or "").strip()
    if not tok:
        raise CoreAppNotConfigured(
            "Не задан токен CoreApp. Выполните вход (логин/пароль) или заполните "
            "LW_COREAPP_TOKEN в backend/.env."
        )
    return tok


def fetch_lesson_text(lesson_id: str, token: Optional[str] = None) -> str:
    """Fetch a single CoreApp lesson and return its cleaned, concatenated text.

    Pulls the embedded ``__PRELOADED_STATE__`` JSON, walks the player blocks, and
    keeps only ``Text`` blocks (skipping quizzes/video/etc.). Uses a plain HTTP
    request with the session cookie — much faster than driving the browser once
    we already hold a token.
    """
    cookies = {"token": _token(token)}
    
    # CoreApp v2 uses /app/player/lesson/, v1 uses /player/lesson/
    url_v2 = f"{settings.coreapp_base}/app/player/lesson/{lesson_id}"
    url_v1 = f"{settings.coreapp_base}/player/lesson/{lesson_id}"
    
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        resp = client.get(url_v2, cookies=cookies, headers=_HEADERS)
        if resp.status_code == 404:
            resp = client.get(url_v1, cookies=cookies, headers=_HEADERS)
        resp.raise_for_status()
        html = resp.text

    match = _STATE_RE.search(html)
    if not match:
        return ""
    try:
        # __PRELOADED_STATE__ often has trailing semi-colons and spaces
        raw_state = match.group(1).strip().removesuffix(";")
        state = json.loads(raw_state)
    except json.JSONDecodeError:
        return ""
    return _blocks_to_text(state.get("player", {}).get("blocks", {}))


def _blocks_to_text(blocks: Any) -> str:
    """Concatenate the cleaned text of all ``Text`` blocks in a lesson player."""
    parts: list[str] = []
    # CoreApp stores blocks either as a dict keyed by id or as a list.
    iterable = blocks.values() if isinstance(blocks, dict) else (blocks or [])
    for block in iterable:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "Text":
            raw = block.get("content", {}).get("text", "")
            cleaned = clean_html(raw)
            if cleaned:
                parts.append(cleaned)
    return " ".join(parts)


# --------------------------------------------------------------------------- #
# State-blob → normalized course tree (pure, unit-testable, no network)
# --------------------------------------------------------------------------- #
# Keys CoreApp might use for the module/lesson groupings — checked in order.
_MODULE_KEYS = ("modules", "sections", "chapters")
_LESSON_KEYS = ("lessons", "items", "children")


def _find_course_node(data: Any) -> Optional[dict]:
    """Recursively locate the dict that holds the course's module→lesson tree.

    A "course" node is any dict with a module-like list (``modules``/``sections``/
    ``chapters``) whose entries themselves carry a lesson-like list. This lets the
    same parser handle the data whether it arrives as ``__PRELOADED_STATE__`` or
    nested inside an API envelope (``{data: {...}}``, ``{result: {...}}``, etc.).
    """
    stack: list[Any] = [data]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            for mkey in _MODULE_KEYS:
                groups = cur.get(mkey)
                if isinstance(groups, list) and any(
                    isinstance(g, dict) and any(isinstance(g.get(lk), list) for lk in _LESSON_KEYS)
                    for g in groups
                ):
                    return cur
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)
    return None


def _lessons_of(module: dict) -> list:
    for lk in _LESSON_KEYS:
        val = module.get(lk)
        if isinstance(val, list):
            return val
    return []


def _extract_course_tree(state: dict) -> dict:
    """Normalize a CoreApp data blob (state or API JSON) into the importer tree.

    Output shape (identical to ``stepik.fetch_course_tree``)::

        {title, sections: [{title, lessons: [{title, coreapp_id,
            steps: [{position, raw_html}]}]}]}

    Lesson bodies may be embedded inline (``blocks``) or fetched later by id.
    Raises ``CoreAppParsingError`` if no course node can be found, so a schema
    change surfaces loudly instead of importing an empty course.
    """
    course = _find_course_node(state)
    if not isinstance(course, dict):
        raise CoreAppParsingError(
            "В данных страницы CoreApp не найден объект курса (модули/уроки)."
        )

    raw_modules: list = []
    for mkey in _MODULE_KEYS:
        if isinstance(course.get(mkey), list):
            raw_modules = course[mkey]
            break
    sections_out: list[dict] = []
    for s_idx, module in enumerate(raw_modules):
        lessons_out: list[dict] = []
        for l_idx, lesson in enumerate(_lessons_of(module)):
            steps_out: list[dict] = []
            blocks = lesson.get("blocks")
            if blocks:
                text = _blocks_to_text(blocks)
                if text:
                    steps_out.append({"position": 1, "raw_html": text})
            lessons_out.append(
                {
                    "title": lesson.get("title") or lesson.get("name") or f"Урок {l_idx + 1}",
                    "coreapp_id": str(
                        lesson.get("id") or lesson.get("uuid") or lesson.get("slug") or ""
                    ),
                    "position": lesson.get("position", l_idx + 1),
                    "steps": steps_out,
                }
            )
        sections_out.append(
            {
                "title": module.get("title") or module.get("name") or f"Модуль {s_idx + 1}",
                "position": module.get("position", s_idx + 1),
                "lessons": lessons_out,
            }
        )

    return {
        "title": course.get("title") or course.get("name") or "Курс CoreApp",
        "sections": sections_out,
    }


# --------------------------------------------------------------------------- #
# Playwright parser
# --------------------------------------------------------------------------- #
class CoreappParser:
    """Headless-browser parser for a single CoreApp course.

    Usage::

        tree = await CoreappParser(request).run_parsing()

    Authentication strategy (two-pass):

    1. **Standalone /app login page** — CoreApp's primary auth UI lives at
       ``https://coreapp.ai/app``.  The React component tree is::

           .Auth > .content > .form > .Login
               .Login > .login-input         (email wrapper, first child)
               .Login > .login-input         (password wrapper, second child)
           .Auth > .content > .send          (submit area, contains <button>)

       Selectors for inputs: ``.Login .login-input input`` (nth 1 = email,
       nth 2 = password).  Submit: ``.Auth .send button``.

    2. **payment-with-auth modal** — when a paid-course URL itself triggers a
       purchase/login dialog the SPA renders a ``.Tabs.-payment-with-auth``
       overlay (Blueprint ``bp5-tab`` based).  We click the bp5-tab titled
       "Войти" / "Вход" to switch to the login tab and reuse the same
       ``.Login`` input selectors.
    """

    # ------------------------------------------------------------------ #
    # Selectors — anchored to stable BEM class names from the production
    # CSS, NOT to generated styled-component hashes or Blueprint id strings
    # that change every build.
    # ------------------------------------------------------------------ #

    # ── Standalone /app login page ─────────────────────────────────────
    # URL to navigate to for the login page.
    LOGIN_PAGE_URL = "https://coreapp.ai/app"
    # Email input — <input name="email"> inside the <form class="Login">.
    EMAIL_INPUT = "form.Login input[name='email']"
    # Password input — <input name="password" type="password">.
    PASSWORD_INPUT = "form.Login input[name='password']"
    # Submit — a Blueprint <div class="Button -auth-send"> (NOT a <button>).
    # Structure: .send > .Button.-auth-send > .bp5-button > span.text"Войти"
    AUTH_SUBMIT = ".Button.-auth-send"
    # "Login" tab label in the payment-with-auth modal.
    MODAL_LOGIN_TAB = ".Tabs.-payment-with-auth .bp5-tab"
    # How long (ms) to wait for post-login networkidle.
    POST_LOGIN_IDLE_MS = 8_000

    def __init__(
        self,
        request: CoreappParsingRequest,
        *,
        headless: bool = True,
        timeout_ms: int = 30_000,
    ) -> None:
        self.request = request
        self.headless = headless
        self.timeout_ms = timeout_ms
        self.token: Optional[str] = None
        self.cookies: list[dict] = []
        self._playwright = None
        self._browser = None
        self._context = None
        self._page = None

    # -- lifecycle ---------------------------------------------------------- #
    async def _init_browser(self) -> None:
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise CoreAppParsingError(
                "Playwright не установлен. Добавьте 'playwright' в зависимости и "
                "выполните `playwright install chromium`."
            ) from exc

        self._playwright = await async_playwright().start()
        try:
            self._browser = await self._playwright.chromium.launch(headless=self.headless)
        except Exception as exc:  # browser binary missing, sandbox, etc.
            await self._cleanup()
            raise CoreAppParsingError(
                "Не удалось запустить headless-браузер. Установите движок командой "
                "`playwright install chromium`."
            ) from exc
        self._context = await self._browser.new_context(user_agent=_USER_AGENT)
        self._page = await self._context.new_page()
        self._page.set_default_timeout(self.timeout_ms)

    async def _cleanup(self) -> None:
        for closer in (
            getattr(self._context, "close", None),
            getattr(self._browser, "close", None),
            getattr(self._playwright, "stop", None),
        ):
            if closer is None:
                continue
            try:
                await closer()
            except Exception:  # noqa: BLE001 - teardown must never mask the real error
                pass

    # -- helpers ------------------------------------------------------------ #
    async def _fill_login_form(self, page) -> None:  # type: ignore[override]
        """Fill the Login form and submit.

        CoreApp's form structure (verified from live DOM)::

            <form class="Login">
                <div class="login-input"><input name="email"  type="text"></div>
                <div class="login-input"><input name="password" type="password"></div>
            </form>
            <div class="send">
                <div class="Button -auth-send">   ← Blueprint div, NOT a <button>
                    <div class="bp5-button …"><span class="text">Войти</span></div>
                </div>
            </div>

        Submission strategy (two attempts):
        1. Press **Enter** on the password field — React's ``onSubmit`` handler
           fires reliably on keyboard Enter even when the submit element is a div.
        2. Fallback: click ``.Button.-auth-send`` in case the form doesn't
           respond to Enter (e.g. custom event binding on the div).
        """
        from playwright.async_api import TimeoutError as PWTimeoutError

        email_loc = page.locator(self.EMAIL_INPUT)
        await email_loc.wait_for(state="visible", timeout=self.timeout_ms)
        await email_loc.fill(self.request.login)

        pwd_loc = page.locator(self.PASSWORD_INPUT)
        await pwd_loc.fill(self.request.password)

        # Primary: Enter on the password field triggers form onSubmit.
        await pwd_loc.press("Enter")

        # Give the SPA a moment to react before checking if we need the fallback.
        try:
            # Wait for a URL change (redirect to dashboard) or networkidle.
            await page.wait_for_function(
                "() => window.location.href !== 'https://coreapp.ai/app/'",
                timeout=5_000,
            )
            return  # URL changed — auth is in progress, caller checks cookies.
        except PWTimeoutError:
            pass  # URL didn't change — try the div click fallback.

        # Fallback: click the Blueprint submit div.
        submit = page.locator(self.AUTH_SUBMIT)
        if await submit.is_visible():
            await submit.click()

    # -- steps -------------------------------------------------------------- #
    async def authenticate(self) -> str:
        """Log in via the CoreApp /app page and capture the ``token`` cookie.

        CoreApp sets the session in an HttpOnly ``token`` cookie (plus
        ``is_logged_in=1``), which is invisible to page JS but readable through
        Playwright's ``context.cookies()``.

        Strategy:
        1. Navigate to the dedicated login page (``/app``) and fill the form.
        2. If the course URL itself opened a payment/auth modal instead,
           switch to the login tab inside that modal and fill the same form.
        3. Verify cookies after network quiets down.
        """
        from playwright.async_api import TimeoutError as PWTimeoutError

        page = self._page
        assert page is not None  # _init_browser ran

        try:
            # ── Step 1: log in via the dedicated /app page ──────────────
            # Use networkidle so the React SPA fully renders before we look
            # for the form (domcontentloaded fires before hydration).
            await page.goto(self.LOGIN_PAGE_URL, wait_until="networkidle")
            # Email input is the reliable indicator that the form is ready.
            try:
                await page.locator(self.EMAIL_INPUT).wait_for(
                    state="visible", timeout=15_000
                )
                await self._fill_login_form(page)
            except PWTimeoutError:
                # The form didn't appear — page may have rendered a different
                # view.  Try clicking visible login-switch links (SwitchMode).
                for trigger_sel in (
                    ".Link.-auth-switch-link.-login",  # "Вход" tab in SwitchMode
                    ".Link.-auth-switch-link",
                ):
                    try:
                        await page.locator(trigger_sel).first.click(timeout=4_000)
                        await page.locator(self.EMAIL_INPUT).wait_for(
                            state="visible", timeout=10_000
                        )
                        await self._fill_login_form(page)
                        break
                    except PWTimeoutError:
                        continue
                else:
                    raise CoreAppAuthError(
                        "Форма входа CoreApp не отобразилась на странице "
                        f"{self.LOGIN_PAGE_URL}. Возможно, сайт изменил разметку "
                        "или требует CAPTCHA."
                    )

            # Poll for the 'token' cookie — more reliable than waiting for
            # networkidle, because the SPA may still fire background requests
            # after the auth API call that sets the cookie completes.
            token = await self._wait_for_token_cookie(timeout_ms=20_000)

        except CoreAppAuthError:
            raise
        except PWTimeoutError as exc:
            raise CoreAppAuthError(
                "Тайм-аут при входе в CoreApp. Проверьте логин/пароль и "
                "доступность сайта."
            ) from exc

        if not token:
            current_url = self._page.url if self._page else "(unknown)"
            raise CoreAppAuthError(
                "Вход в CoreApp не подтверждён: cookie 'token' не появился после входа. "
                "Возможные причины: неверный логин/пароль, CAPTCHA, или сайт изменил "
                f"механизм аутентификации. URL после входа: {current_url}"
            )
        self.token = token
        return token

    async def _wait_for_token_cookie(self, timeout_ms: int = 20_000) -> Optional[str]:
        """Poll the browser context's cookies until 'token' appears or timeout.

        Returns the token string, or ``None`` if it never appeared.
        """
        import time
        deadline = time.monotonic() + timeout_ms / 1000
        while time.monotonic() < deadline:
            cookies = await self._context.cookies()
            tok = next((c["value"] for c in cookies if c["name"] == "token"), None)
            if tok:
                self.cookies = cookies
                return tok
            await asyncio.sleep(0.4)
        # Final snapshot for diagnostics.
        self.cookies = await self._context.cookies()
        return None

    async def fetch_course_data(self) -> dict:
        """Navigate to the course and extract its structure from v2 API responses.

        CoreApp renders client-side.  We drive the authenticated browser to the
        course URL, intercept all JSON responses from v2.coreapp.ai, and build
        the course tree.  After the browser pass we also retry the most
        important endpoint directly via httpx using the full cookie jar (which
        now includes v2.coreapp.ai session cookies set during the page load).
        """
        page = self._page
        assert page is not None

        course_id = _extract_course_id_from_url(self.request.url)

        # ── Browser pass: navigate + intercept v2 API responses ──────────────
        captured: list[tuple[str, Any]] = []

        async def _collect(resp) -> None:
            ct = resp.headers.get("content-type", "")
            if "application/json" not in ct:
                return
            try:
                body = await resp.json()
                captured.append((resp.url, body))
            except Exception:  # noqa: BLE001
                pass

        page.on("response", _collect)
        from playwright.async_api import TimeoutError as PWTimeoutError
        try:
            # SPAs often never reach true networkidle due to analytics/polling.
            # 15 seconds is plenty to capture the initial API calls.
            await page.goto(self.request.url, wait_until="networkidle", timeout=15000)
        except PWTimeoutError:
            pass
        finally:
            page.remove_listener("response", _collect)

        # Full cookie jar after page load (includes v2.coreapp.ai cookies).
        all_cookies = await self._context.cookies()
        cookie_jar = {c["name"]: c["value"] for c in all_cookies}

        # Check __PRELOADED_STATE__ blob in the HTML (React often deletes the JS var).
        state: Optional[dict] = None
        html = await page.content()
        match = _STATE_RE.search(html)
        if match:
            try:
                raw_state = match.group(1).strip().removesuffix(";")
                state = json.loads(raw_state)
            except json.JSONDecodeError:
                pass

        if isinstance(state, dict):
            tree = _try_extract_tree(state)
            if tree and tree["sections"]:
                await self._backfill_lessons(tree)
                return tree
            else:
                captured.append(("__PRELOADED_STATE__", state))

        # Prioritise course-plan/available, then complete-settings, then rest.
        def _priority(item: tuple) -> int:
            url, _ = item
            if "course-plan" in url:
                return 0
            if "complete-settings" in url:
                return 1
            return 2

        for url, body in sorted(captured, key=_priority):
            tree = _try_extract_tree(body)
            if tree and tree["sections"]:
                await self._backfill_lessons(tree)
                return tree

        # ── httpx retry with full cookie jar ─────────────────────────────────
        if course_id:
            for v2_url in [
                f"{_V2_BASE}/course-plan/available/{course_id}",
                f"{_V2_BASE}/course/complete-settings/{course_id}/",
                f"{_V2_BASE}/courses/{course_id}",
                f"{_V2_BASE}/course/{course_id}",
            ]:
                try:
                    data = await asyncio.to_thread(
                        _fetch_v2_endpoint_cookies, v2_url, cookie_jar, self.request.url
                    )
                    if not isinstance(data, (dict, list)):
                        continue
                    tree = _try_extract_tree(data)
                    if tree and tree["sections"]:
                        await self._backfill_lessons(tree)
                        return tree
                except Exception:  # noqa: BLE001
                    continue

        # ── Diagnostics: show JSON structure hints to aid parser fixes ────────
        hint_parts: list[str] = []
        for url, body in captured:
            # We want to see ALL JSON responses now, not just v2
            short = url.split("?")[0][-100:]  # keep last 100 chars to avoid huge URLs
            
            # Unwrap for diagnostics
            if isinstance(body, dict) and "payload" in body:
                body = body.get("payload")
                
            if isinstance(body, list):
                keys = list(body[0].keys()) if body and isinstance(body[0], dict) else []
                hint_parts.append(f"  {short}\n    → payload is list[{len(body)}], item keys: {keys}")
            elif isinstance(body, dict):
                hint = f"  {short}\n    → payload is dict keys: {list(body.keys())}"
                for nested_key in ("coursePlans", "courseTree", "plan", "data", "result"):
                    if nested_key in body:
                        hint += f"\n      → {nested_key} type: {type(body[nested_key]).__name__}"
                        if isinstance(body[nested_key], dict):
                            hint += f"\n        → keys: {list(body[nested_key].keys())}"
                            for k, v in body[nested_key].items():
                                if isinstance(v, list) and v and isinstance(v[0], dict):
                                    hint += f"\n        → ['{k}'][0] keys: {list(v[0].keys())}"
                        elif isinstance(body[nested_key], list) and body[nested_key]:
                            mod = body[nested_key][0]
                            if isinstance(mod, dict):
                                hint += f"\n      → {nested_key}[0] keys: {list(mod.keys())}"
                                for k, v in mod.items():
                                    if isinstance(v, list) and v and isinstance(v[0], dict):
                                        hint += f"\n        → {nested_key}[0]['{k}'][0] keys: {list(v[0].keys())}"
                hint_parts.append(hint)
            else:
                hint_parts.append(f"  {short}\n    → payload type: {type(body).__name__}")

        urls_only = sorted({u.split("?")[0] for u, _ in captured})
        diag = "\n".join(hint_parts) if hint_parts else "\n".join(urls_only)
        
        if isinstance(state, dict):
            diag += f"\n\n__PRELOADED_STATE__ keys: {list(state.keys())}"
            if "course" in state and isinstance(state["course"], dict):
                diag += f"\n  state['course'] keys: {list(state['course'].keys())}"
            if "player" in state and isinstance(state["player"], dict):
                diag += f"\n  state['player'] keys: {list(state['player'].keys())}"
                
        raise CoreAppParsingError(
            "Не удалось автоматически определить структуру курса CoreApp.\n"
            "Структура перехваченных ответов:\n" + (diag or "(JSON-ответов не найдено)")
        )


    async def _backfill_lessons(self, tree: dict) -> None:
        """Fill lessons that had no inline body using the cookie-token HTTP path."""
        for section in tree["sections"]:
            for lesson in section["lessons"]:
                if lesson["steps"]:
                    continue
                coreapp_id = lesson.get("coreapp_id")
                if not coreapp_id:
                    continue
                text = await asyncio.to_thread(fetch_lesson_text, coreapp_id, self.token)
                if text:
                    lesson["steps"].append({"position": 1, "raw_html": text})

    async def run_parsing(self) -> dict:
        """Full lifecycle: launch → authenticate → fetch → teardown."""
        try:
            await self._init_browser()
            await self.authenticate()
            return await self.fetch_course_data()
        finally:
            await self._cleanup()


# --------------------------------------------------------------------------- #
# Persistence — shares the importer/stepik tree shape
# --------------------------------------------------------------------------- #
def import_course_from_coreapp(
    db: Session,
    course_id: int,
    request: CoreappParsingRequest,
) -> Course:
    """Parse a CoreApp course (login + walk) and persist it into ``course_id``."""
    course = db.get(Course, course_id)
    if course is None:
        raise ValueError(f"Course {course_id} not found")

    # Drive the async parser to completion from this synchronous worker.
    tree = asyncio.run(CoreappParser(request).run_parsing())

    # Replace previous structure (re-import is destructive, same as Stepik).
    for section in list(course.sections):
        db.delete(section)
    db.flush()

    if not (course.title or "").strip():
        course.title = tree.get("title", course.title)

    steps_total = sum(
        len(l.get("steps", []))
        for s in tree.get("sections", [])
        for l in s.get("lessons", [])
    )
    course.import_steps_total = steps_total
    course.import_steps_done = 0
    db.commit()

    done = 0
    COMMIT_EVERY = 25
    for s_idx, s_data in enumerate(tree.get("sections", []), start=1):
        section = Section(
            course_id=course.id,
            title=s_data.get("title", f"Модуль {s_idx}"),
            position=s_data.get("position", s_idx),
        )
        db.add(section)
        db.flush()
        for l_idx, l_data in enumerate(s_data.get("lessons", []), start=1):
            lesson = Lesson(
                section_id=section.id,
                title=l_data.get("title", f"Урок {l_idx}"),
                position=l_data.get("position", l_idx),
            )
            db.add(lesson)
            db.flush()
            for st_idx, st_data in enumerate(l_data.get("steps", []), start=1):
                raw_html = st_data.get("raw_html", st_data.get("content", ""))
                # If the course URL has /app/, we assume lessons also need /app/
                base_path = "/app/player/lesson" if "/app/" in request.url else "/player/lesson"
                db.add(
                    Step(
                        lesson_id=lesson.id,
                        position=st_data.get("position", st_idx),
                        raw_html=raw_html,
                        content_text=clean_html(raw_html),
                        step_url=f"{settings.coreapp_base.rstrip('/')}{base_path}/{l_data.get('coreapp_id', '')}",
                    )
                )
                done += 1
                if done % COMMIT_EVERY == 0:
                    course.import_steps_done = done
                    db.commit()

    course.import_steps_done = done
    course.is_parsed = True
    course.import_date = datetime.now(timezone.utc)
    db.flush()
    reindex_all_for_course(db, course.id)
    db.commit()
    db.refresh(course)
    return course
