"""Application exceptions and consistent HTTP error response handlers."""

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = structlog.get_logger(__name__)


class AppError(Exception):
    """Base exception carrying a safe API error code and client message."""

    def __init__(self, code: str, message: str, status_code: int) -> None:
        """Initialize an application error for the API response."""
        self.code = code
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class UnauthorizedError(AppError):
    """Raised when a request does not contain a valid bearer token."""

    def __init__(self) -> None:
        """Initialize a generic authorization error without token details."""
        super().__init__("UNAUTHORIZED", "Valid bearer token required", 401)


class ServiceConfigurationError(AppError):
    """Raised when runtime credentials required by a service are unavailable."""

    def __init__(self) -> None:
        """Initialize a safe configuration error without exposing key material."""
        super().__init__("SERVICE_CONFIGURATION_ERROR", "Service is not configured", 500)


class LLMProviderError(AppError):
    """Raised when an upstream LLM provider call fails or times out."""

    def __init__(self, message: str = "Upstream LLM request failed") -> None:
        """Initialize a safe provider error without exposing internal payloads."""
        super().__init__("LLM_PROVIDER_ERROR", message, 502)


def _request_id(request: Request) -> str:
    """Read the request ID assigned by middleware, with a safe fallback."""
    return str(getattr(request.state, "request_id", "unknown"))


def _error_response(
    request: Request,
    code: str,
    message: str,
    status_code: int,
    details: list[dict[str, str]] | None = None,
) -> JSONResponse:
    """Build the standard JSON error envelope."""
    error: dict[str, object] = {
        "code": code,
        "message": message,
        "request_id": _request_id(request),
    }
    if details:
        error["details"] = details
    return JSONResponse(
        status_code=status_code,
        content={"error": error},
        headers={"X-Request-ID": _request_id(request)},
    )


async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
    """Convert a typed application error into the standard response envelope."""
    return _error_response(request, exc.code, exc.message, exc.status_code)


async def handle_http_error(
    request: Request,
    exc: StarletteHTTPException,
) -> JSONResponse:
    """Convert framework HTTP errors without returning internal detail."""
    message = str(exc.detail) if isinstance(exc.detail, str) else "Request failed"
    return _error_response(request, "HTTP_ERROR", message, exc.status_code)


async def handle_validation_error(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Return field-specific validation feedback without echoing submitted values."""
    details = [_validation_detail(error) for error in exc.errors()]
    message = "; ".join(detail["message"] for detail in details)
    return _error_response(
        request,
        "VALIDATION_ERROR",
        message or "Request validation failed",
        422,
        details,
    )


def _validation_detail(error: dict[str, object]) -> dict[str, str]:
    """Translate a Pydantic error into a safe field name and plain message."""
    location = error.get("loc", ())
    parts = list(location) if isinstance(location, tuple | list) else []
    source = str(parts.pop(0)) if parts and parts[0] in {"body", "query", "path"} else ""
    field = ".".join(str(part) for part in parts if not isinstance(part, int))
    if not field:
        field = {
            "body": "request body",
            "query": "query parameters",
            "path": "path parameters",
        }.get(source, "request")

    error_type = str(error.get("type", ""))
    context = error.get("ctx")
    constraints = context if isinstance(context, dict) else {}
    if error_type == "missing":
        message = f"{field} is required"
    elif error_type == "json_invalid":
        message = "Request body must contain valid JSON"
    elif error_type in {"uuid_parsing", "uuid_type"}:
        message = f"{field} must be a valid UUID"
    elif error_type in {"int_parsing", "int_type"}:
        message = f"{field} must be an integer"
    elif error_type in {"float_parsing", "float_type"}:
        message = f"{field} must be a number"
    elif error_type == "string_too_short":
        minimum = constraints.get("min_length", 1)
        message = f"{field} must contain at least {minimum} characters"
    elif error_type == "string_too_long":
        maximum = constraints.get("max_length", "the allowed")
        message = f"{field} must contain no more than {maximum} characters"
    elif error_type == "string_pattern_mismatch":
        if field == "intent":
            message = "intent must be either 'help' or 'personal'"
        else:
            message = f"{field} has an invalid format or value"
    elif error_type == "too_short":
        if field == "module_content":
            message = "module_content must not be empty"
        else:
            minimum = constraints.get("min_length", 1)
            message = f"{field} must contain at least {minimum} item(s)"
    elif error_type in {"greater_than_equal", "greater_than"}:
        operator = "at least" if error_type == "greater_than_equal" else "greater than"
        limit = constraints.get("ge", constraints.get("gt", "the allowed value"))
        message = f"{field} must be {operator} {limit}"
    elif error_type in {"less_than_equal", "less_than"}:
        operator = "at most" if error_type == "less_than_equal" else "less than"
        limit = constraints.get("le", constraints.get("lt", "the allowed value"))
        message = f"{field} must be {operator} {limit}"
    elif error_type == "extra_forbidden":
        message = f"{field} is not allowed"
    elif error_type in {"dict_type", "model_type", "model_attributes_type"}:
        message = f"{field} must be an object"
    elif error_type == "string_type":
        message = f"{field} must be a string"
    elif error_type == "url_parsing":
        message = f"{field} must be a valid HTTP or HTTPS URL"
    elif error_type == "literal_error" and field == "provider":
        message = "provider must be either 'openai' or 'gemini'"
    elif error_type == "literal_error" and field == "type":
        message = "type must be either 'embedding' or 'conversation'"
    elif error_type == "literal_error" and field == "distance_metric":
        message = "distance_metric must be 'cosine', 'euclidean', or 'inner_product'"
    elif error_type == "value_error" and field in {
        "provider",
        "type",
        "model",
        "dimensions",
        "distance_metric",
        "api_key",
        "base_url",
    }:
        raw_message = str(error.get("msg", f"{field} is invalid"))
        message = raw_message.removeprefix("Value error, ")
    elif error_type == "value_error" and field in {
        "message",
        "revision_label",
        "flow_key",
        "product_type",
        "title",
        "version",
    }:
        message = f"{field} must not be blank"
    else:
        message = f"{field} is invalid"
    return {"field": field, "message": message}


async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    """Log an unexpected server failure and return a non-sensitive error."""
    logger.error(
        "unhandled_exception",
        request_id=_request_id(request),
        exception_type=type(exc).__name__,
        exc_info=(type(exc), exc, exc.__traceback__),
    )
    return _error_response(request, "INTERNAL_SERVER_ERROR", "An unexpected error occurred", 500)


def register_exception_handlers(app: FastAPI) -> None:
    """Register consistent handlers for application and framework errors."""
    app.add_exception_handler(AppError, handle_app_error)  # type: ignore[arg-type]
    app.add_exception_handler(StarletteHTTPException, handle_http_error)  # type: ignore[arg-type]
    app.add_exception_handler(RequestValidationError, handle_validation_error)  # type: ignore[arg-type]
    app.add_exception_handler(Exception, handle_unexpected_error)
