"""Guard against oversized request bodies before they are parsed or stored."""

from collections.abc import Callable, Iterable

from starlette.datastructures import Headers
from starlette.formparsers import MultiPartParser
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class BodyTooLarge(Exception):
    """Raised inside the receive channel when the request body exceeds the limit."""


def keep_uploads_in_memory(max_body_bytes: int) -> None:
    """Raise Starlette's spool threshold so uploads within the limit never reach the disk.

    Starlette writes a file part to a temporary file once it is larger than
    ``MultiPartParser.spool_max_size`` (1 MB by default). Setting it to the body
    limit keeps every accepted upload in memory, as NFR-3.2 requires. This
    changes a class attribute, so it applies to the whole process, and a test
    guards it against changes in future Starlette versions.

    Args:
        max_body_bytes: Largest request body the application accepts.
    """
    MultiPartParser.spool_max_size = max_body_bytes


class BodySizeLimitMiddleware:
    """Reject request bodies larger than a limit while they are still being received.

    A declared ``Content-Length`` over the limit is rejected without reading the
    body. Otherwise the bytes that arrive are counted, because the header may be
    missing or wrong, and reading stops as soon as the limit is passed.
    """

    def __init__(
        self,
        app: ASGIApp,
        max_body_bytes: int,
        paths: Iterable[str],
        reject: Callable[[], Response],
    ) -> None:
        """Create the middleware.

        Args:
            app: The wrapped ASGI application.
            max_body_bytes: Largest body accepted on the guarded paths.
            paths: Request paths that are guarded; other paths pass through.
            reject: Factory for the response sent when the limit is exceeded.
        """
        self.app = app
        self.max_body_bytes = max_body_bytes
        self.paths = frozenset(paths)
        self.reject = reject

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Handle one ASGI connection."""
        if scope["type"] != "http" or scope["path"] not in self.paths:
            await self.app(scope, receive, send)
            return

        declared = Headers(scope=scope).get("content-length")
        if declared is not None and declared.isdigit() and int(declared) > self.max_body_bytes:
            await self.reject()(scope, receive, send)
            return

        received = 0
        exceeded = False

        async def counting_receive() -> Message:
            nonlocal received, exceeded
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body_bytes:
                    exceeded = True
                    raise BodyTooLarge
            return message

        async def guarded_send(message: Message) -> None:
            # Once the limit is passed, whatever the app answers (often a 400
            # for "cannot parse body") is dropped; the 413 below replaces it.
            if not exceeded:
                await send(message)

        try:
            await self.app(scope, counting_receive, guarded_send)
        except Exception:
            if not exceeded:
                raise

        if exceeded:
            await self.reject()(scope, receive, send)
