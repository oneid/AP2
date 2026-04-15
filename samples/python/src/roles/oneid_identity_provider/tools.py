"""Tools for the OneID Identity Provider Agent.

OneID verifies user identity and returns a JWT Verifiable Credential
containing the verified claims (scopes) requested by the Relying Party.
The verification method (e.g. UK Open Banking, document scan) is an
implementation detail not exposed to the RP — only the verified scopes
and assurance level are returned.

The verification flow mirrors the OTP challenge pattern:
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


IDENTITY_CREDENTIAL_DATA_KEY = "oneid.IdentityCredential"

# A structurally realistic but cryptographically invalid mock JWT for demo use.
_MOCK_JWT = (
    "eyJhbGciOiJFUzI1NiIsInR5cCI6InZjK2p3dCJ9"
    ".eyJzdWIiOiJ1c2VyIiwiaXNzIjoiaHR0cHM6Ly9vbmVpZC51ayIsImlhdCI6MTc0NTA3"
    "MDAwMCwidmMiOnsiY3JlZGVudGlhbFN1YmplY3QiOnsiYWdlX292ZXJfMTgiOnRydWV9fX0"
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
      await _complete_identity_verification(updater, valid_until=valid_until)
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
    valid_until: str | None = None,
) -> None:
  """Returns the mock JWT Verifiable Credential after successful authentication.

  In production OneID would return a signed JWT VC from https://oneid.uk.
  For this demo the JWT is structurally realistic but not cryptographically
  valid — the proof.jwt is a placeholder.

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
  credential = {
      "type": "VerifiableCredential",
      "issuer": "https://oneid.uk",
      "issuance_date": datetime.now(timezone.utc).isoformat(),
      "credential_subject": {
          "verified_scopes": ["age_over_18", "openid"],
          "age_over_18": True,
          "assurance_level": "high",
          "framework": "UK_DIATF",
      },
      "proof": {
          "type": "jwt",
          "jwt": _MOCK_JWT,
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
