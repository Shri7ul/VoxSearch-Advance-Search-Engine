"""Security primitives for the VoxSearch backend (Phase 1).

This package holds small, dependency-light helpers that are shared by the
service and HTTP layers:

* :mod:`app.security.token_cipher` - authenticated encryption for OAuth tokens
  at rest.
* :mod:`app.security.principal` - the opaque authenticated-principal boundary.

Nothing here opens a network connection, reads ``.env`` directly, or logs a
secret.
"""
