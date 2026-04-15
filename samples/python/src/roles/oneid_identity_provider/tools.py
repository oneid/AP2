# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tools for the OneID Identity Provider Agent.

OneID verifies user identity via UK Open Banking. The verification flow
mirrors the OTP challenge pattern used by the merchant payment processor:

  1. First call (current_task is None):  issue an identity challenge.
  2. Second call (same task_id, challenge_response present): validate the
     response and return a mock JWT Verifiable Credential containing verified
     claims (age_over_18, bank, framework, assurance_level).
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
  if current_task is None:
    await _raise_identity_challenge(updater)
    return

  if current_task.status.state == TaskState.input_required:
    challenge_response = (
        message_utils.find_data_part("challenge_response", data_parts) or ""
    )
    if challenge_response:
      await _complete_identity_verification(updater)
    else:
      # Re-issue the challenge if no response was provided.
      await _raise_identity_challenge(updater)


async def _raise_identity_challenge(updater: TaskUpdater) -> None:
  """Issues the OneID bank-authentication challenge.

  In a real OneID flow the user would be redirected to their banking app to
  authenticate. Here we mock this as a chat-based confirmation, matching the
  same pattern the demo uses for the OTP challenge.

  Args:
    updater: The task updater.
  """
  challenge_data = {
      "type": "identity_verification",
      "display_text": (
          "OneID needs to verify your age for this purchase. Your bank "
          "(Lloyds Bank) will confirm you are 18+ via UK Open Banking. "
          "In a real flow you would be redirected to your banking app to "
          "authenticate with biometrics or PIN. "
          "(Demo: type 'confirm' to simulate completing bank authentication)"
      ),
  }
  text_part = TextPart(text="Identity verification required.")
  data_part = DataPart(data={"challenge": challenge_data})
  message = updater.new_agent_message(
      parts=[Part(root=text_part), Part(root=data_part)]
  )
  await updater.requires_input(message=message)


async def _complete_identity_verification(updater: TaskUpdater) -> None:
  """Returns the mock JWT Verifiable Credential after successful authentication.

  In production OneID would return a signed JWT VC from https://oneid.uk.
  For this demo the JWT is structurally realistic but not cryptographically
  valid — the proof.jwt is a placeholder.

  Args:
    updater: The task updater.
  """
  credential = {
      "type": "VerifiableCredential",
      "issuer": "https://oneid.uk",
      "issuance_date": datetime.now(timezone.utc).isoformat(),
      "credential_subject": {
          "age_over_18": True,
          "verification_method": "uk_open_banking",
          "bank": "Lloyds Bank",
          "assurance_level": "high",
          "framework": "UK_DIATF",
      },
      "proof": {
          "type": "jwt",
          "jwt": _MOCK_JWT,
      },
  }
  data_part = DataPart(data={IDENTITY_CREDENTIAL_DATA_KEY: credential})
  await updater.add_artifact([Part(root=data_part)])
  success_message = updater.new_agent_message(
      parts=[Part(root=TextPart(text="Identity verification successful."))]
  )
  await updater.complete(message=success_message)
