"""Лимит на «дорогие» операции: разбор PDF и вызовы GigaChat.

Зачем. На публичном сервере чужие люди не должны тратить нашу квоту токенов.
Обычные страницы и расчёт вердиктов (/policy, /scenario, /question) ничего не стоят,
их не ограничиваем. Ограничиваем только то, что обращается к GigaChat.

Как подключить. В обработчике, ПРЯМО ПЕРЕД первым обращением к GigaChat
(после проверки, что файл — PDF нужного размера, чтобы мусорные запросы не съедали лимит):

    from fastapi import Request
    import usage_limit

    @app.post("/analyze")
    async def analyze_upload(request: Request, file: UploadFile = File(...)):
        ...проверки файла...
        usage_limit.guard(request)   # при превышении ответит 429
        ...разбор через GigaChat...

Правила по умолчанию: не больше 2 разборов с одного адреса за последние 24 часа
и не больше 40 на весь сервер. Окно скользящее, а не «до полуночи».

Настройка через переменные окружения (на сервере задаются в службе systemd):
    LIMIT_PER_IP_PER_DAY   разборов с одного адреса за 24 часа (по умолчанию 2)
    LIMIT_GLOBAL_PER_DAY   разборов на весь сервер за 24 часа (по умолчанию 40)
    LIMIT_ALLOW_IPS        адреса без лимита, через запятую (например, адрес команды)
    LIMIT_DISABLED         1 — выключить лимит (для локальной разработки и тестов)
    USAGE_LIMIT_FILE       путь к файлу со счётчиками; без него счётчики живут в памяти
                           и обнуляются при перезапуске службы
    TRUST_PROXY_HEADERS    1 — брать адрес клиента из X-Forwarded-For; включать, только
                           если перед приложением стоит ровно один свой прокси (nginx).
                           Иначе заголовок подделывается, и лимит обходится.
    CLIENT_IP_HEADER       имя заголовка, в котором прокси передаёт настоящий адрес клиента
                           (например, cf-connecting-ip за Cloudflare). Если задан и в запросе есть,
                           берём адрес из него, иначе работаем как раньше. Включать, только если
                           прокси сам перезаписывает этот заголовок, а клиент подделать его не может.
    LIMIT_DEBUG            1 — писать в журнал (уровень WARNING) адрес соединения и все заголовки с
                           адресом клиента при каждом дорогом запросе. Для разовой проверки, чего
                           сервер видит за прокси; после проверки выключить: это настоящие адреса.

Ограничения. Адрес — не человек: за одним адресом может сидеть много людей, а один человек
может сменить адрес. Для защиты квоты этого достаточно, для учёта пользователей — нет.
В файле счётчиков хранятся не адреса, а их хэши.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import pathlib
import tempfile
import threading
import time
from typing import Callable, Iterable

from fastapi import HTTPException, Request

log = logging.getLogger(__name__)

DAY_SECONDS = 24 * 60 * 60


class LimitExceeded(Exception):
    """Лимит исчерпан. `scope` — "ip" или "global", `retry_after` — через сколько секунд освободится место."""

    def __init__(self, scope: str, retry_after: int) -> None:
        super().__init__(f"лимит исчерпан ({scope}), повторить через {retry_after} с")
        self.scope = scope
        self.retry_after = retry_after


def _hash_ip(ip: str) -> str:
    return hashlib.sha256(ip.encode("utf-8")).hexdigest()[:16]


class UsageLimiter:
    def __init__(
        self,
        per_ip: int = 2,
        global_cap: int = 40,
        window_s: int = DAY_SECONDS,
        *,
        allow_ips: Iterable[str] = (),
        state_file: str | os.PathLike[str] | None = None,
        clock: Callable[[], float] = time.time,
        enabled: bool = True,
    ) -> None:
        if per_ip < 1 or global_cap < 1 or window_s < 1:
            raise ValueError("per_ip, global_cap и window_s должны быть положительными")
        self.per_ip = per_ip
        self.global_cap = global_cap
        self.window_s = window_s
        self.allow_ips = {ip.strip() for ip in allow_ips if ip.strip()}
        self.state_file = pathlib.Path(state_file) if state_file else None
        self.clock = clock
        self.enabled = enabled
        self._lock = threading.Lock()
        self._by_ip: dict[str, list[float]] = {}
        self._all: list[float] = []
        self._load()

    def consume(self, ip: str) -> None:
        """Занимает одно место в лимите или бросает `LimitExceeded`."""
        if not self.enabled or ip in self.allow_ips:
            return
        key = _hash_ip(ip)
        with self._lock:
            now = self.clock()
            self._prune(now)
            mine = self._by_ip.get(key, [])
            if len(mine) >= self.per_ip:
                raise LimitExceeded("ip", self._retry_after(mine, now))
            if len(self._all) >= self.global_cap:
                raise LimitExceeded("global", self._retry_after(self._all, now))
            self._by_ip.setdefault(key, []).append(now)
            self._all.append(now)
            self._save()

    def _retry_after(self, stamps: list[float], now: float) -> int:
        # Место освободится, когда самая старая отметка выйдет из окна.
        return max(1, math.ceil(stamps[0] + self.window_s - now))

    def _prune(self, now: float) -> None:
        border = now - self.window_s
        self._all = [t for t in self._all if t > border]
        fresh: dict[str, list[float]] = {}
        for key, stamps in self._by_ip.items():
            kept = [t for t in stamps if t > border]
            if kept:
                fresh[key] = kept
        self._by_ip = fresh

    def _load(self) -> None:
        if self.state_file is None or not self.state_file.exists():
            return
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            self._all = sorted(float(t) for t in data["all"])
            self._by_ip = {str(k): sorted(float(t) for t in v) for k, v in data["by_ip"].items()}
        except (OSError, ValueError, KeyError, TypeError):
            # Битый файл не должен ронять сервис. Счётчики начинаются заново.
            log.warning("Файл счётчиков %s не прочитан, начинаем с нуля", self.state_file)
            self._all, self._by_ip = [], {}

    def _save(self) -> None:
        if self.state_file is None:
            return
        payload = json.dumps({"all": self._all, "by_ip": self._by_ip})
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.state_file.parent, prefix=".usage_", suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp, self.state_file)
        except OSError:
            # Лимит продолжает работать в памяти, но после перезапуска обнулится.
            log.warning("Не удалось записать файл счётчиков %s", self.state_file)


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def client_ip(request: Request, trust_proxy: bool = False, header: str | None = None) -> str:
    """Адрес клиента.

    Если задан `header` (его выставляет и перезаписывает наш прокси) и он есть в запросе, берём адрес из него.
    Иначе за доверенным прокси берём последнюю запись X-Forwarded-For: её дописал наш прокси.
    """
    if header:
        value = request.headers.get(header, "").split(",")[0].strip()
        if value:
            return value
    if trust_proxy:
        forwarded = request.headers.get("x-forwarded-for", "")
        parts = [p.strip() for p in forwarded.split(",") if p.strip()]
        if parts:
            return parts[-1]
    return request.client.host if request.client else "unknown"


_default: UsageLimiter | None = None
_default_lock = threading.Lock()


def get_limiter() -> UsageLimiter:
    """Общий для процесса счётчик; настройки читаются из окружения при первом обращении."""
    global _default
    with _default_lock:
        if _default is None:
            _default = UsageLimiter(
                per_ip=_env_int("LIMIT_PER_IP_PER_DAY", 2),
                global_cap=_env_int("LIMIT_GLOBAL_PER_DAY", 40),
                allow_ips=os.environ.get("LIMIT_ALLOW_IPS", "").split(","),
                state_file=os.environ.get("USAGE_LIMIT_FILE") or None,
                enabled=not _env_flag("LIMIT_DISABLED"),
            )
        return _default


def reset_default_limiter() -> None:
    """Сбросить общий счётчик (нужно тестам и после смены переменных окружения)."""
    global _default
    with _default_lock:
        _default = None


def guard(request: Request) -> None:
    """Вызывать прямо перед тратой токенов. При превышении лимита отвечает 429 и заголовком Retry-After."""
    limiter = get_limiter()
    header = os.environ.get("CLIENT_IP_HEADER", "").strip() or None
    ip = client_ip(request, trust_proxy=_env_flag("TRUST_PROXY_HEADERS"), header=header)
    if _env_flag("LIMIT_DEBUG"):
        log.warning(
            "usage_limit debug: peer=%s x-forwarded-for=%r cf-connecting-ip=%r true-client-ip=%r "
            "x-real-ip=%r выбран_адрес=%s",
            request.client.host if request.client else None,
            request.headers.get("x-forwarded-for"),
            request.headers.get("cf-connecting-ip"),
            request.headers.get("true-client-ip"),
            request.headers.get("x-real-ip"),
            ip,
        )
    try:
        limiter.consume(ip)
    except LimitExceeded as exc:
        if exc.scope == "ip":
            detail = (
                f"Лимит исчерпан: с одного адреса можно разобрать не больше {limiter.per_ip} "
                "документов в сутки. Попробуйте позже."
            )
        else:
            detail = "На сегодня разборы документов закончились. Попробуйте завтра."
        raise HTTPException(
            status_code=429,
            detail=detail,
            headers={"Retry-After": str(exc.retry_after)},
        ) from exc
