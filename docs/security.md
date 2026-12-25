# Security and operational isolation

The production application connects to a trading account and must distinguish private operator access from any portfolio demonstration. This document describes implemented security boundaries; it does not disclose the private panel's source, credentials, endpoint or detailed host configuration.

## Separation of responsibilities

```mermaid
flowchart TD
    U[Authorized operator] --> A[Private authenticated panel]
    A --> R[Read-only ledger access]
    A --> C[Restricted entry-control operation]
    C --> B[Trading service]
    B --> X[Exchange adapter]
    B --> D[(Market ledgers)]
    D --> R
    D --> S[Online backup worker]
    B --> J[Service journal]
    J --> N[Protected notification worker]
```

| Boundary | Implemented mechanism |
|---|---|
| Application process | Dedicated non-root service account, filesystem restrictions and explicit writable runtime directories. |
| Credentials | Separate environment/configuration files, outside the published source. |
| Private panel login | Password hashing using scrypt, time-based one-time password verification, failed-login throttling and replay checks. |
| Session and request handling | Signed session cookies with Secure, HttpOnly and SameSite restrictions in deployed HTTPS mode; session age/idle checks, CSRF and origin validation for control requests. |
| Browser defenses | Content Security Policy, framing and content-type protections, no-store behavior for private pages. |
| Data access | SQLite read-only panel connections; manual entry pause/resume is a separate controlled write, not exchange order submission. |
| Privileged alert execution | Root-owned reviewed alert files in a protected directory, with non-writable executable ancestors. Application source copies are not the privileged execution path. |
| Backup access | Unprivileged worker, validated standalone database snapshots and restrictive permissions on new backup files. |

## Verified controls and boundaries

The private panel's 99-test suite passed on the deployed VM, covering login, access control, CSRF, ordinary replay rejection, session behavior and read-only ledger access. The suite does not establish resistance to every concurrent authentication attempt, browser or network attack. The privileged notification worker was verified through executable-path and ownership checks, a successful log watcher run and receipt of a test notification. No deliberate trading-service crash was used to test the failure hook. These are specific verified controls, not a comprehensive penetration test or security certification.

A manual entry pause is not an emergency exchange-wide stop: it gates new submissions when controls are refreshed and does not cancel existing positions. A portfolio viewer must not be granted the private panel's credentials, control path, or direct database access. No public-facing operational control endpoint is included in this repository.

## Publication boundary

The selected code is an offline showcase. Live configuration, credential files, trained artifacts, raw market datasets, production data, access details, private incident reports and the private panel implementation are withheld. Treat `.gitignore` as a safeguard, not a substitute for selecting and reviewing publishable files. See [source scope](source-scope.md) and [cloud infrastructure](cloud-infrastructure.md).
