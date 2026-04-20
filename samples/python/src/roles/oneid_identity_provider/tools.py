"""Tools for the OneID Identity Provider Agent.

AP2 EXTENSION (OneID demo): The AP2 spec does not define an "Identity
Credential Provider" role or specify how identity verification is initiated,
completed, or communicated between agents via A2A. This entire module is a
demo extension illustrating how such a role *could* be integrated within the
AP2 agent-to-agent trust model.

The verified credential returned here uses the key ap2.identityCredential —
a proposed generic key for the Identity Credential Provider role. In a future
AP2 revision, a canonical mechanism for conveying identity assertions between
agents would standardise this key.
See the AP2 roadmap: https://ap2-protocol.org/specification/#roadmap

OneID verifies user identity and returns a JWT Verifiable Credential
containing the verified claims (scopes) requested by the Relying Party.
The verification method (e.g. UK Open Banking, document scan) is an
implementation detail not exposed to the RP — only the verified scopes
and assurance level are returned.

The verification flow mirrors the OTP challenge pattern used by the
merchant payment processor:
  1. First call (current_task is None):  issue an identity challenge.
  2. Second call (same task_id, challenge_response present): validate the
     response and return a mock JWT VC containing verified_scopes,
     assurance_level, and framework.
"""

from datetime import datetime
from datetime import timezone
from typing import Any

from a2a.server.tasks.task_updater import TaskUpdater
from a2a.types import DataPart
from a2a.types import Part
from a2a.types import Task
from a2a.types import TaskState
from a2a.types import TextPart
from common import message_utils


# AP2 EXTENSION: non-standard data key for the identity credential returned
# by OneID. AP2 v0.1 defines no canonical key for user-side identity
# assertions travelling between agents.
# See: https://ap2-protocol.org/specification/#roadmap
IDENTITY_CREDENTIAL_DATA_KEY = "ap2.identityCredential"

# Structurally realistic but cryptographically invalid mock JWTs for demo use.
# TODO(production): remove both. The real JWT is issued by the OneID token
# endpoint after the user completes bank authentication and is returned as a
# signed ES256 vc+jwt. See _complete_identity_verification below.

# Age verification only (HITL): credentialSubject contains age_over_18 only.
_MOCK_JWT_AGE = (
    "eyJhbGciOiJFUzI1NiIsInR5cCI6InZjK2p3dCJ9"
    ".eyJzdWIiOiJ1c2VyIiwiaXNzIjoiaHR0cHM6Ly9vbmVpZC51ayIsImlhdCI6MTc0NTA3"
    "MDAwMCwidmMiOnsiY3JlZGVudGlhbFN1YmplY3QiOnsiYWdlX292ZXJfMTgiOnRydWV9fX0"
    ".DEMO_SIGNATURE_NOT_CRYPTOGRAPHICALLY_VALID"
)

# Full identity (HOOTL): credentialSubject contains openid, profile, date_of_birth, age_over_18.
_MOCK_JWT_IDENTITY = (
    "eyJhbGciOiJFUzI1NiIsInR5cCI6InZjK2p3dCJ9"
    ".eyJzdWIiOiJ1c2VyIiwiaXNzIjoiaHR0cHM6Ly9vbmVpZC51ayIsImlhdCI6MTc0NTA3"
    "MDAwMCwidmMiOnsiY3JlZGVudGlhbFN1YmplY3QiOnsib3BlbmlkIjp0cnVlLCJwcm9maWxlIjp7"
    "ImdpdmVuX25hbWUiOiJCdWdzIiwiZmFtaWx5X25hbWUiOiJCdW5ueSIsIm5hbWUiOiJCdWdzIEJ1"
    "bm55In0sImRhdGVfb2ZfYmlydGgiOiIxOTQwLTA3LTI3IiwiYWdlX292ZXJfMTgiOnRydWV9fX0"
    ".DEMO_SIGNATURE_NOT_CRYPTOGRAPHICALLY_VALID"
)


async def handle_verify_identity(
    data_parts: list[dict[str, Any]],
    updater: TaskUpdater,
    current_task: Task | None,
) -> None:
  """Handles an identity verification request.

  First call: issues a bank-authentication challenge (requires_input).
  Second call (same task_id): validates the response and returns a JWT VC.

  Args:
    data_parts: The incoming data parts from the A2A message.
    updater: The task updater for managing task state.
    current_task: The current task, or None if this is a new request.
  """
  verification_requirements = (
      message_utils.find_data_part("verification_requirements", data_parts) or {}
  )
  # Scope the credential to the caller-supplied expiry (e.g. CartMandate or
  # IntentMandate expiry) so it cannot be reused beyond the current session.
  valid_until = verification_requirements.get("valid_until")

  if current_task is None:
    await _raise_identity_challenge(updater)
    return

  if current_task.status.state == TaskState.input_required:
    challenge_response = (
        message_utils.find_data_part("challenge_response", data_parts) or ""
    )
    if challenge_response:
      include_profile = bool(verification_requirements.get("profile"))
      await _complete_identity_verification(
          updater,
          auth_code=challenge_response,
          valid_until=valid_until,
          include_profile=include_profile,
      )
    else:
      # Re-issue the challenge if no response was provided.
      await _raise_identity_challenge(updater)


async def _raise_identity_challenge(updater: TaskUpdater) -> None:
  """Issues the OneID identity verification challenge.

  In a real OneID flow the user would be redirected to their chosen
  identity provider (e.g. their bank via UK Open Banking, or a document
  scan service) to authenticate. Here we mock this as a chat-based
  confirmation, matching the same pattern the demo uses for the OTP
  challenge.

  TODO(production): Replace this stub with a real OneID OIDC journey:

    1. Build the authorization URL for OneID's controller (from OID discovery
       `authorization_endpoint`, typically `…/v2/authorize`) with `client_id`,
       `redirect_uri` (registered for the RP), `response_type=code`,
       `scope` (e.g. `openid` + claim scopes such as `age_over_18`), `state`,
       and PKCE (`code_challenge`, `code_challenge_method=S256`) per integration.

    2. Send the user to that URL; they complete verification inside OneID (e.g.
       bank / IDV). Do not simulate that step in chat.

    3. After success, the browser returns to `redirect_uri` with `code` and
       `state`. Your backend (not the chat) exchanges the code at `POST …/token`
       with the `code_verifier` and client authentication.

    4. Pass through challenge_data whatever the UI needs to open the journey
       (full authorize URL and `state` for correlation). Remove the
       “(Demo: type 'confirm'…)” prompt when this is live.

    The A2A `requires_input` call remains the same — the calling agent receives
    the redirect URL in the DataPart and surfaces it to the user's browser; only
    how that URL is produced (real authorize URL vs demo prompt) changes.

  TODO(demo): We do not assume OneID exposes OpenID4VCI, `jwt_vc_json`, or a
  credential endpoint. Any VC-shaped artifact for downstream agents is created
  or wrapped inside this OneID agent demo, not fetched from OneID.

  Args:
    updater: The task updater.
  """
  challenge_data = {
      "type": "identity_verification",
      "display_text": (
          "OneID needs to verify your identity for this purchase. "
          "In a real flow you would be redirected to your chosen identity "
          "provider to authenticate (e.g. via UK Open Banking or document "
          "scan). OneID will confirm the requested claims on your behalf. "
          "(Demo: type 'confirm' to simulate completing identity verification)"
      ),
  }
  text_part = TextPart(text="Identity verification required.")
  data_part = DataPart(data={"challenge": challenge_data})
  message = updater.new_agent_message(
      parts=[Part(root=text_part), Part(root=data_part)]
  )
  await updater.requires_input(message=message)


async def _complete_identity_verification(
    updater: TaskUpdater,
    auth_code: str = "",
    valid_until: str | None = None,
    include_profile: bool = False,
) -> None:
  """Returns the mock JWT Verifiable Credential after successful authentication.

  DEMO NOTE: The credential below is W3C VC-shaped but not compliant (missing
  @context, snake_case field names, fake JWT) and not cryptographically secure
  (the outer JSON is unsigned — claim values could be altered undetected).
  Fine for a demo; not for production.

  TODO(production): Replace the mock credential with real claims from OneID's
  OIDC flow only:

    1. `auth_code` contains the authorization code that arrived at your
       `redirect_uri` callback (delivered here as the A2A `challenge_response`).
       Exchange it at `POST …/token` with `grant_type=authorization_code`,
       `code=auth_code`, `redirect_uri`, `code_verifier`, and client
       authentication.

    2. Read verified attributes from `id_token` (JWT) and/or `GET …/userinfo`
       with `Authorization: Bearer <access_token>`. Map those claims into the
       structure AP2 expects.

    3. Validate tokens as required (issuer, audience, signature, expiry).

    4. Drop or adjust demo-only fields that are not in real responses.

    To make the result cryptographically verifiable by a downstream merchant
    or payment processor, wrap the verified claims in a proper `vc+jwt` — a
    JWT signed with OneID's ES256 private key, with `typ: vc+jwt` in the
    header and the credential subject in the `vc` claim. Verifiers then fetch
    OneID's public key from `https://oneid.uk/.well-known/jwks.json` and
    verify the signature without trusting the shopping agent's word.

  TODO(demo): The W3C `VerifiableCredential`-style object, `proof.jwt`, and any
  jwt_vc_json / OID4VCI semantics are mocked here for the sample. OneID is not
  assumed to issue that format; remove `_MOCK_JWT` only when you either stop
  pretending to emit a VC or replace it with a clearly labeled adapter built on
  OIDC claims from step 1-2.

  Args:
    updater: The task updater.
    valid_until: ISO 8601 expiry copied from the IntentMandate's intent_expiry.
      When present, the credential is scoped to this time so it cannot be
      reused beyond the current transaction session.
  """
  # The credential_subject contains only the verified claims (scopes) that
  # were requested and confirmed. The verification method (e.g. which bank
  # or document provider was used) is an internal OneID detail and is NOT
  # returned to the Relying Party.
  if include_profile:
    credential_subject = {
        "verified_scopes": ["openid", "profile", "date_of_birth", "age_over_18"],
        "openid": True,
        "profile": {
            "given_name": "Bugs",
            "family_name": "Bunny",
            "name": "Bugs Bunny",
        },
        "date_of_birth": "1940-07-27",
        "age_over_18": True,
        "assurance_level": "high",
        "framework": "UK_DIATF",
    }
    mock_jwt = _MOCK_JWT_IDENTITY
  else:
    credential_subject = {
        "verified_scopes": ["age_over_18", "openid"],
        "age_over_18": True,
        "assurance_level": "high",
        "framework": "UK_DIATF",
    }
    mock_jwt = _MOCK_JWT_AGE

  credential = {
      "type": "VerifiableCredential",
      "issuer": "https://oneid.uk",
      "issuance_date": datetime.now(timezone.utc).isoformat(),
      "credential_subject": credential_subject,
      "proof": {
          "type": "jwt",
          "jwt": mock_jwt,
      },
  }
  if valid_until:
    # Bind the credential lifetime to the session expiry supplied by the caller.
    credential["expiration_date"] = valid_until
  data_part = DataPart(data={IDENTITY_CREDENTIAL_DATA_KEY: credential})
  await updater.add_artifact([Part(root=data_part)])
  success_message = updater.new_agent_message(
      parts=[Part(root=TextPart(text="Identity verification successful."))]
  )
  await updater.complete(message=success_message)
