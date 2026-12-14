"""Error hierarchy parsed from RFC 9457 problem+json responses."""

from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx
from pydantic import ValidationError

from multivoice.models import Problem


class MultiVoiceError(Exception):
    """Base error for all SDK failures."""


class APIConnectionError(MultiVoiceError):
    """Network-level failure talking to the API."""


class APITimeoutError(APIConnectionError):
    """The request timed out."""


class APIError(MultiVoiceError):
    """An error response from the API, parsed from problem+json.

    Attributes:
        problem: The parsed RFC 9457 problem object.
        status_code: HTTP status of the response.
        code: Stable MultiVoice problem code.
        request_id: Server request ID, when present.
        retry_after: Seconds from the Retry-After header, when present
            (meaningful on 429 responses).
    """

    def __init__(
        self,
        problem: Problem,
        request_id: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        """Initialize from a problem object and response metadata."""
        super().__init__(problem.detail or problem.title)
        self.problem = problem
        self.status_code = problem.status
        self.code = problem.code
        self.request_id = request_id
        self.retry_after = retry_after


class InvalidRequestError(APIError):
    """Malformed body or parameters (invalid_request)."""


class AuthenticationError(APIError):
    """Missing or invalid API key (unauthorized)."""


class ForbiddenError(APIError):
    """Action not allowed for this plan or account (forbidden)."""


class AudioQualityNotAllowedError(ForbiddenError):
    """Requested audio quality exceeds the plan (audio_quality_not_allowed)."""


class ConsentRequiredError(ForbiddenError):
    """Cloning requires verified consent (consent_required)."""


class NotFoundError(APIError):
    """Unknown voice or job (voice_not_found, job_not_found)."""


class TextTooLongError(APIError):
    """Text exceeds the plan limit (text_too_long); split the text."""


class ConsentVerificationFailedError(APIError):
    """Liveness or speaker match failed (consent_verification_failed)."""


class RateLimitError(APIError):
    """Rate limited (rate_limited); back off using retry_after."""


class QuotaExceededError(RateLimitError):
    """Daily quota exhausted (quota_exceeded)."""


class ConcurrencyLimitError(RateLimitError):
    """Too many concurrent streams (concurrency_limit)."""


class InternalServerError(APIError):
    """Server fault (internal_error); retry with an idempotency key."""


_CODE_MAP: dict[str, type[APIError]] = {
    "invalid_request": InvalidRequestError,
    "unauthorized": AuthenticationError,
    "forbidden": ForbiddenError,
    "audio_quality_not_allowed": AudioQualityNotAllowedError,
    "consent_required": ConsentRequiredError,
    "voice_not_found": NotFoundError,
    "job_not_found": NotFoundError,
    "text_too_long": TextTooLongError,
    "consent_verification_failed": ConsentVerificationFailedError,
    "quota_exceeded": QuotaExceededError,
    "concurrency_limit": ConcurrencyLimitError,
    "rate_limited": RateLimitError,
    "internal_error": InternalServerError,
}

_STATUS_MAP: dict[int, type[APIError]] = {
    400: InvalidRequestError,
    401: AuthenticationError,
    403: ForbiddenError,
    404: NotFoundError,
    429: RateLimitError,
    500: InternalServerError,
    502: InternalServerError,
    503: InternalServerError,
    504: InternalServerError,
}


def parse_retry_after(value: str | None) -> float | None:
    """Parse a Retry-After header: delay-seconds or an HTTP-date.

    Args:
        value: Raw header value, if present.

    Returns:
        Non-negative seconds to wait, or None when absent/unparseable.
        HTTP-dates are converted to seconds from now (clamped at 0).
    """
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


def error_from_problem(
    problem: Problem,
    request_id: str | None = None,
    retry_after: float | None = None,
) -> APIError:
    """Build the typed error for a problem object.

    Args:
        problem: Parsed problem details.
        request_id: Server request ID, if known.
        retry_after: Retry-After seconds, if known.

    Returns:
        The most specific error class for the problem code.
    """
    error_cls = _CODE_MAP.get(problem.code) or _STATUS_MAP.get(problem.status, APIError)
    return error_cls(problem, request_id, retry_after)


def error_from_response(response: httpx.Response) -> APIError:
    """Build the typed error for an error response.

    Args:
        response: A response with status >= 400 (body already read).

    Returns:
        The typed error; non-problem bodies fall back to a synthetic
        problem derived from the HTTP status.
    """
    try:
        problem = Problem.model_validate(response.json())
    except (ValueError, ValidationError):
        problem = Problem(
            type="about:blank",
            title=response.reason_phrase or "HTTP error",
            status=response.status_code,
            code="internal_error" if response.status_code >= 500 else "invalid_request",
        )
    return error_from_problem(
        problem,
        request_id=response.headers.get("X-Request-ID"),
        retry_after=parse_retry_after(response.headers.get("Retry-After")),
    )
