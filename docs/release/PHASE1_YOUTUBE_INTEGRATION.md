# Phase 1 — Production YouTube Integration

Status: **BLOCKED — implementation complete, live verification unavailable**

This document records what Phase 1 actually implements, how it was verified, and
what remains unverified. It does not create Goal 51 and does not modify the
accepted 50-goal roadmap in `progress.md`.

## 1. Scope

Phase 1 connects the existing YouTube library code to an HTTP flow:

1. OAuth consent start and callback routes.
2. Authenticated-principal boundary.
3. Encrypted token persistence.
4. Refresh, revoke, and disconnect lifecycle.
5. Authenticated channel association.
6. Caption acquisition → transcript → aligned sentences → indexing.

Non-goals: background workers (Phase 2), real database/infrastructure
provisioning (Phase 3), ML inference (Phase 4), live search UI (Phase 5), and
public launch (Phase 6). No Phase 2–6 work was started.

## 2. HTTP surface

Mounted under `API_PREFIX` (default `/api/v1`):

| Method | Path | Purpose |
|---|---|---|
| GET | `/auth/youtube/authorize` | Issue principal-bound state and return Google's consent URL as JSON |
| GET | `/auth/youtube/callback` | Validate state, exchange the code, resolve the channel, persist the connection |
| GET | `/auth/youtube/connections` | List the caller's token-free connections |
| POST | `/auth/youtube/connections/{id}/refresh` | Force one token refresh |
| POST | `/auth/youtube/connections/{id}/disconnect` | Best-effort provider revoke, then always delete locally |

Implementation: `backend/app/api/youtube_auth.py`, mounted in
`backend/app/main.py`.

Security properties:

- Every route requires `request.state.principal`; no header, query, cookie, or
  body field can select a principal (`backend/app/api/principal.py`).
- Missing authentication returns HTTP 401 with
  `{"detail": {"code": "authentication_required", ...}}`.
- No caller-supplied redirect URL is accepted, so there is no open redirect.
- Responses containing an authorization URL or connection metadata send
  `Cache-Control: no-store` and `Referrer-Policy: no-referrer`.
- Tokens, authorization codes, state values, client secrets, and provider
  response bodies never appear in responses or error messages.
- Callback inputs are length-bounded by FastAPI validation
  (`code` ≤ 512, `state` ≤ 128, `error` ≤ 64).

## 3. OAuth flow and state

Files: `backend/app/youtube/oauth.py`,
`backend/app/youtube/authorization_state.py`.

- Consent requests both `youtube.readonly` and `youtube.force-ssl`.
- Redirect URIs with embedded credentials are rejected.
- Token exchange requires the caption scope and a `Bearer` token type.
- State is cryptographically random (32 bytes, URL-safe base64), TTL-bounded
  (600 s), capacity-bounded (256 entries), single-use, and bound to the
  principal that started the flow.
- A callback presented by a different principal burns the state and is
  rejected (login-CSRF defense).
- The process-wide state store is intentionally in memory. A multi-worker
  deployment must use a shared store or sticky routing; otherwise callbacks can
  fail closed with HTTP 400 on the wrong worker. This is an availability
  limitation, not a bypass.

## 4. Token persistence and encryption

Files: `backend/app/security/token_cipher.py`,
`backend/app/services/youtube_credentials.py`,
`backend/app/repositories/youtube_credentials.py`,
`backend/app/db/models.py`,
`backend/migrations/versions/d1f4a7b9c2e5_phase1_youtube_oauth_credentials.py`.

- New table `voxsearch.youtube_oauth_credentials`:
  one row per `(principal_id, channel_id)`, FK to `voxsearch.channels.id`
  with `ON DELETE CASCADE`, unique `(principal_id, channel_id)`, lookup index on
  `channel_id`, non-blank CHECK constraints.
- Access and refresh tokens are stored only as authenticated ciphertext using
  Fernet (AES-128-CBC + HMAC-SHA256, random IV, authentication tag).
- `encryption_key_id` is stored beside each ciphertext to support future
  rotation.
- Reconnecting under a different key id does **not** relabel an old refresh
  ciphertext with the new key id; the stale refresh token is discarded so the
  creator reconnects rather than silently losing the ability to refresh.
- Missing or invalid `OAUTH_TOKEN_ENCRYPTION_KEY` fails closed with a typed
  error; nothing is persisted and the HTTP layer returns 503.
- A row encrypted under a different key id is rejected before decryption.
- No plaintext token, ciphertext, or client secret is logged or returned by the
  service or HTTP layer.
- Every read is scoped by `principal_id`; a different principal receives
  `CredentialNotFoundError` (HTTP 404), not another user's connection.

The migration is **DDL-only and additive**. It has been rendered and inspected
offline against the PostgreSQL dialect, but it has **not been applied** to any
database. Applying it requires explicit approval.

## 5. Token lifecycle

File: `backend/app/youtube/token_lifecycle.py`.

- Refresh uses the official token endpoint with `grant_type=refresh_token`.
- Refresh responses require a non-empty access token, integer `expires_in` in
  `1..604800`, `Bearer` token type, and (when present) the caption scope.
- `refresh_token` rotation is optional; when Google omits it, the stored refresh
  token is preserved.
- `invalid_grant` / `invalid_token` / `access_denied` are typed rejections. The
  service then deletes the local connection and reports that reconnection is
  required.
- Revocation uses the official revoke endpoint.
- Disconnect always deletes the local row, even when the provider call is
  rejected, unavailable, or the local ciphertext cannot be decrypted. The
  response reports `remote_revoked` and `remote_error` so the creator can
  revoke access manually in their Google account if needed.

## 6. Channel association

File: `backend/app/youtube/channel_identity.py`.

- After code exchange, the service calls
  `channels.list(part=snippet, mine=true)` with the fresh Bearer token.
- Exactly one channel is required. Zero means the Google account has no YouTube
  channel (HTTP 409); more than one is treated as malformed.
- Channel id, title, and description are validated before persistence.
- The channel row is created or updated in the same transaction as the
  credential upsert.
- No API key is used for this lookup, and the token never appears in an error.

## 7. Caption → transcript → indexing

File: `backend/app/services/caption_indexing_service.py`.

Pipeline:

```
YouTubeTranscriptAdapter.fetch_transcript()
  -> TranscriptInput (verbatim VTT cue text + cue windows)
  -> Goal 10 segment_sentences()
  -> Goal 12 derive_aligned_sentences() with no words/tokens
  -> IndexingAutomationService.run(transcript, aligned_sentences)
```

- Caption cues are segment-level evidence. Sentences split from one cue share
  that cue's window and are marked `SEGMENT_LEVEL`; the code never invents
  word-level timings.
- Missing/inaccessible captions return `captions_unavailable`.
- Malformed captions, conversion failures, and indexing failures return
  `failed` with a closed reason label.
- `indexed` is returned only after the automation reports matching chunk and
  persisted counts. A partial persistence result is reported as `failed`.
- Content-rights eligibility is enforced downstream by the existing ingestion
  boundary used by `IndexingAutomationService`; this bridge does not bypass it.

## 8. Configuration

`backend/.env.example` documents placeholders only:

```text
OAUTH_TOKEN_ENCRYPTION_KEY=your-fernet-key-placeholder
OAUTH_TOKEN_ENCRYPTION_KEY_ID=v1
```

Generate a real key inside the git-ignored `.env`:

```powershell
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

`cryptography` was added to `backend/requirements.txt` and
`backend/requirements-lock.txt`.

## 9. Test evidence (offline)

Focused Phase 1 suites:

```powershell
backend\.venv\Scripts\python.exe -m pytest `
  tests\test_youtube_oauth.py `
  tests\test_youtube_oauth_routes.py `
  tests\test_youtube_token_cipher.py `
  tests\test_youtube_token_lifecycle.py `
  tests\test_youtube_token_persistence.py `
  tests\test_youtube_channel_identity.py `
  tests\test_youtube_authorization_state.py `
  tests\test_caption_indexing_service.py `
  tests\test_phase1_migration.py -q
```

Result: **239 passed, 1 warning**.

Full backend suite:

```powershell
backend\.venv\Scripts\python.exe -m pytest -q
```

Result: **1940 passed, 5 skipped, 1 warning**.

Additional checks:

- `py_compile` on all changed Python files: clean.
- `pip check`: no broken requirements.
- `git diff --check`: clean (line-ending warnings only).

These tests use real models, repositories, services, FastAPI routing, and
Alembic offline rendering. Provider calls are replaced with fakes; no live
Google or PostgreSQL call was made.

## 10. Live verification checklist

| Check | Status | Reason |
|---|---|---|
| Real OAuth consent with a Google client | **BLOCKED** | No client credentials/consent in this environment |
| Real authorization-code exchange | **BLOCKED** | Depends on consent |
| Real channel identity lookup | **BLOCKED** | Depends on a real token |
| Encrypted row persisted in PostgreSQL | **NOT VERIFIED** | No PostgreSQL/pgvector runtime |
| Phase 1 migration applied | **NOT VERIFIED** | No database; approval required |
| Real refresh against Google | **BLOCKED** | No real refresh token |
| Real revoke/disconnect against Google | **BLOCKED** | No real token |
| Caption download for an authorized video | **BLOCKED** | No authorized eligible video |
| Caption → indexing against real DB/embeddings | **NOT VERIFIED** | No database or ML runtime |
| Cross-principal isolation with a real identity system | **BLOCKED** | No end-user identity system exists |
| Multi-worker OAuth state sharing | **NOT VERIFIED** | No multi-worker deployment |
| Key rotation / re-encryption of existing rows | **NOT IMPLEMENTED** | Key id is stored; rotation tooling is future work |

## 11. Security audit (Phase 1 code)

| Severity | Finding | Disposition |
|---|---|---|
| Critical | None found in the implemented Phase 1 path | — |
| High | Account isolation depends on an upstream identity system that does not exist | **BLOCKED**; `get_principal` fails closed and trusts no headers |
| High | CSRF protection for state-changing routes depends on the future auth/session design | **BLOCKED**; no cookie auth exists today |
| Medium | OAuth state is process-local, so multi-worker callbacks fail closed | Documented; use a shared store or sticky routing before scaling |
| Medium | Key rotation is not implemented; rotating the key makes old rows undecryptable | Fails closed; re-encryption tooling required before rotation |
| Medium | A failed remote revoke leaves the provider token valid even though the local row is deleted | Response reports `remote_error`; manual revocation is documented |
| Medium | No rate limiting on authorize/callback/refresh/disconnect | Deploy a gateway/rate limiter before public exposure |
| Medium | Channel metadata is global; another principal connecting the same channel can update its title/description | No credential or token exposure; review shared-channel ownership before multi-tenant use |
| Low | No audit log for connect/refresh/disconnect | Add structured audit events before production |
| Low | Fixed 60-second refresh skew; no per-deployment tuning | Configurable later if needed |
| Informational | Encryption protects data at rest, not a compromised process environment | Key management/KMS is a deployment responsibility |
| Informational | Principal ids are opaque strings with no user table | Real identity mapping is BLOCKED pending Phase 3/auth work |

No Critical defect was found in the code written for Phase 1. Acceptance is
still blocked because the live integration and the identity boundary cannot be
verified here.

## 12. Rollback

- Code: revert the Phase 1 commit/files. No existing table or column is altered.
- Database: `alembic downgrade c9d4f1a6b2e3` drops only
  `voxsearch.youtube_oauth_credentials` and its index.
- Secrets: remove `OAUTH_TOKEN_ENCRYPTION_KEY` to make credential persistence
  fail closed; existing ciphertext becomes unreadable without the key.

## 13. Final Phase 1 verdict

**`PHASE 1 BLOCKED — IMPLEMENTATION PARTIAL`**

The implementation is code-complete and covered by offline tests, but the label
reflects the required live-verification gate: no real Google consent, real
PostgreSQL persistence, real caption download, real indexing run, or real
identity-based isolation check was possible in this environment.
