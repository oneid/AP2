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

"""Tools used by the Shopping Agent.

Each agent uses individual tools to handle distinct tasks throughout the
shopping and purchasing process, such as updating a cart or initiating payment.
"""

import base64
from datetime import datetime
from datetime import timezone
import json
import os
import uuid

from a2a.types import Artifact
from google.adk.tools.tool_context import ToolContext

from .remote_agents import credentials_provider_client
from .remote_agents import merchant_agent_client
from .remote_agents import oneid_identity_provider_client
from ap2.types.contact_picker import ContactAddress
from ap2.types.mandate import CART_MANDATE_DATA_KEY
from ap2.types.mandate import CartMandate
from ap2.types.mandate import IntentMandate
from ap2.types.mandate import PAYMENT_MANDATE_DATA_KEY
from ap2.types.mandate import PaymentMandate
from ap2.types.mandate import PaymentMandateContents
from ap2.types.payment_receipt import PAYMENT_RECEIPT_DATA_KEY
from ap2.types.payment_receipt import PaymentReceipt
from ap2.types.payment_request import PaymentResponse
from common import artifact_utils
from common.a2a_message_builder import A2aMessageBuilder


async def update_cart(
    shipping_address: ContactAddress,
    tool_context: ToolContext,
    debug_mode: bool = False,
) -> str:
  """Notifies the merchant agent of a shipping address selection for a cart.

  Args:
    shipping_address: The user's selected shipping address.
    tool_context: The ADK supplied tool context.
    debug_mode: Whether the agent is in debug mode.

  Returns:
    The updated CartMandate.
  """
  chosen_cart_id = tool_context.state["chosen_cart_id"]
  if not chosen_cart_id:
    raise RuntimeError("No chosen cart mandate found in tool context state.")

  message = (
      A2aMessageBuilder()
      .set_context_id(tool_context.state["shopping_context_id"])
      .add_text("Update the cart with the user's shipping address.")
      .add_data("cart_id", chosen_cart_id)
      .add_data("shipping_address", shipping_address)
      .add_data("shopping_agent_id", "trusted_shopping_agent")
      .add_data("debug_mode", debug_mode)
      .build()
  )
  task = await merchant_agent_client.send_a2a_message(message)

  updated_cart_mandate = artifact_utils.only(
      _parse_cart_mandates(task.artifacts)
  )

  tool_context.state["cart_mandate"] = updated_cart_mandate
  tool_context.state["shipping_address"] = shipping_address

  return updated_cart_mandate


async def request_identity_verification(
    tool_context: ToolContext,
    debug_mode: bool = False,
) -> str:
  """Requests identity verification from the OneID Identity Provider.

  Sends an A2A request to OneID and returns the challenge text to present
  to the user. Works in both HITL and HOOTL flows:
  - HITL: called after update_cart; credential is scoped to the CartMandate's
    expiry (the transaction window).
  - HOOTL: called after create_intent_mandate; credential is scoped to the
    IntentMandate's expiry (the delegation window).

  Stores the OneID task ID in state for use by complete_identity_verification.

  AP2 EXTENSION (OneID demo): The AP2 spec does not define when or how a
  user-side identity credential is obtained for either HITL or HOOTL flows.
  In HITL we obtain it at cart co-signing time; in HOOTL at intent-signing
  time. Neither is described in the spec.
  HITL ref: https://ap2-protocol.org/topics/core-concepts/#cart-mandate
  HOOTL ref: https://ap2-protocol.org/specification/#412-the-intent-mandate

  Args:
    tool_context: The ADK supplied tool context.
    debug_mode: Whether the agent is in debug mode.

  Returns:
    The challenge display text to show to the user.
  """
  # Scope the credential to whichever mandate is active in this session.
  # In HITL the CartMandate is present after update_cart; in HOOTL only the
  # IntentMandate exists (no cart has been selected yet).
  cart_mandate = tool_context.state.get("cart_mandate")
  intent_mandate = tool_context.state.get("intent_mandate")
  if cart_mandate:
    valid_until = cart_mandate.contents.cart_expiry
  elif intent_mandate:
    valid_until = intent_mandate.intent_expiry
  else:
    valid_until = None

  # shopping_context_id is set by find_products; in HOOTL (no find_products
  # call) it may not be present, so we omit it rather than raise a KeyError.
  context_id = tool_context.state.get("shopping_context_id")
  builder = A2aMessageBuilder()
  if context_id:
    builder = builder.set_context_id(context_id)
  message = (
      builder
      .add_text("verify_identity")
      .add_data("verification_requirements", {
          "age_over_18": True,
          "profile": cart_mandate is None,
          "date_of_birth": cart_mandate is None,
          "valid_until": valid_until,
      })
      .add_data("debug_mode", debug_mode)
      .build()
  )
  task = await oneid_identity_provider_client.send_a2a_message(message)
  tool_context.state["oneid_task_id"] = task.id
  tool_context.state["oneid_include_profile"] = cart_mandate is None

  if task.status and task.status.message:
    for part in (task.status.message.parts or []):
      data = getattr(part.root, "data", None)
      if data and "challenge" in data:
        return data["challenge"].get("display_text", "")

  return (
      "OneID requires you to verify your identity. "
      "Type 'confirm' to simulate completing verification."
  )


async def complete_identity_verification(
    confirmation: str,
    tool_context: ToolContext,
    debug_mode: bool = False,
) -> str:
  """Completes identity verification with the user's confirmation.

  Re-sends the verification request to OneID with the user's response using
  the existing task ID, mirroring the OTP challenge-response pattern. Stores
  the resulting credential in state for use by cosign_cart_mandate (HITL) or
  cosign_intent_mandate (HOOTL).

  AP2 EXTENSION (OneID demo): Storing the credential here for reuse at
  mandate co-signing time is not described in the AP2 spec.
  HITL ref: https://ap2-protocol.org/topics/core-concepts/#cart-mandate
  HOOTL ref: https://ap2-protocol.org/specification/#412-the-intent-mandate

  Args:
    confirmation: The user's confirmation response.
    tool_context: The ADK supplied tool context.
    debug_mode: Whether the agent is in debug mode.

  Returns:
    Human-readable verification result including the verified claims.
  """
  oneid_task_id = tool_context.state.get("oneid_task_id")
  if not oneid_task_id:
    raise RuntimeError(
        "No OneID task ID found. Call request_identity_verification first."
    )

  cart_mandate = tool_context.state.get("cart_mandate")
  intent_mandate = tool_context.state.get("intent_mandate")
  if cart_mandate:
    valid_until = cart_mandate.contents.cart_expiry
  elif intent_mandate:
    valid_until = intent_mandate.intent_expiry
  else:
    valid_until = None

  context_id = tool_context.state.get("shopping_context_id")
  builder = A2aMessageBuilder()
  if context_id:
    builder = builder.set_context_id(context_id)
  message = (
      builder
      .set_task_id(oneid_task_id)
      .add_text("verify_identity")
      .add_data("verification_requirements", {
          "age_over_18": True,
          "profile": tool_context.state.get("oneid_include_profile", False),
          "date_of_birth": tool_context.state.get("oneid_include_profile", False),
          "valid_until": valid_until,
      })
      .add_data("challenge_response", confirmation)
      .add_data("debug_mode", debug_mode)
      .build()
  )
  task = await oneid_identity_provider_client.send_a2a_message(message)

  identity_credential = None
  for artifact in (task.artifacts or []):
    for part in (artifact.parts or []):
      data = getattr(part.root, "data", None)
      if data and "oneid.IdentityCredential" in data:
        identity_credential = data["oneid.IdentityCredential"]
        break

  if identity_credential:
    tool_context.state["identity_credential"] = identity_credential
    subject = identity_credential.get("credential_subject", {})
    scopes = ", ".join(subject.get("verified_scopes", []))
    return (
        f"Identity verification successful. "
        f"Verified scopes: {scopes}. "
        f"Framework: {subject.get('framework')}, "
        f"assurance level: {subject.get('assurance_level')}. "
        f"Issuer: {identity_credential.get('issuer')}."
    )

  return "Identity verification failed or returned no credential."


def cosign_cart_mandate(tool_context: ToolContext) -> str:
  """Attaches the verified OneID identity credential to the current CartMandate.

  This is the explicit co-signing step that binds the user's verified identity
  to the merchant's signed cart offer. The CartMandate already carries the
  merchant's authorization (merchant_authorization field); this step adds the
  user-side identity (identity_credential field).

  Must be called after update_cart (which fetches the final merchant-signed
  CartMandate including shipping) and before sign_mandates_on_user_device.

  AP2 EXTENSION (OneID demo): The AP2 spec states the Cart Mandate should
  contain "verifiable identities for the payer and payee" and be
  "cryptographically signed by the user, binding their identity and
  authorization to a specific transaction", but defines no field for the
  user-side identity. We populate the `identity_credential` extension field
  with the credential obtained at intent-confirmation time.
  See: https://ap2-protocol.org/topics/core-concepts/#cart-mandate

  Args:
    tool_context: The ADK supplied tool context.

  Returns:
    A confirmation message describing the co-signing result.
  """
  cart_mandate: CartMandate = tool_context.state.get("cart_mandate")
  if not cart_mandate:
    raise RuntimeError("No cart mandate found in state. Call update_cart first.")

  identity_credential = tool_context.state.get("identity_credential")
  if not identity_credential:
    return (
        "No OneID identity credential found in state — CartMandate not"
        " co-signed. Identity verification may not have been completed."
    )

  cart_mandate.identity_credential = (
      base64.urlsafe_b64encode(
          json.dumps(identity_credential, separators=(",", ":")).encode()
      ).decode().rstrip("=")
  )
  tool_context.state["cart_mandate"] = cart_mandate

  subject = identity_credential.get("credential_subject", {})
  scopes = ", ".join(subject.get("verified_scopes", []))
  return (
      f"CartMandate co-signed with verified OneID identity. "
      f"Verified scopes: {scopes}. "
      f"Framework: {subject.get('framework')}, "
      f"assurance level: {subject.get('assurance_level')}. "
      f"The merchant's cart offer is now bound to the user's verified identity."
  )


def set_hootl_payment_method(
    payment_method_alias: str,
    tool_context: ToolContext,
) -> str:
  """Records the pre-authorised payment method on the current IntentMandate.

  In HOOTL flows the user authorises a payment method at delegation time so
  the agent can pay without the user being present. Must be called after
  the payment_method_collector returns and BEFORE cosign_intent_mandate, so
  that the payment authorisation is part of what the user's identity is bound
  to when the IntentMandate is co-signed.

  AP2 spec Section 4.1.2 lists "Chargeable Payment Methods" as a component
  of the IntentMandate; v0.1 defines no field schema for it. We store the
  credentials-provider alias as a placeholder for that data.
  See: https://ap2-protocol.org/specification/#412-the-intent-mandate

  Args:
    payment_method_alias: The alias returned by the payment_method_collector.
    tool_context: The ADK supplied tool context.

  Returns:
    Confirmation that the payment method was recorded on the IntentMandate.
  """
  intent_mandate: IntentMandate = tool_context.state.get("intent_mandate")
  if not intent_mandate:
    raise RuntimeError(
        "No IntentMandate in state. Call create_intent_mandate first."
    )
  intent_mandate.payment_method_reference = payment_method_alias
  tool_context.state["intent_mandate"] = intent_mandate
  return (
      f"Payment method '{payment_method_alias}' recorded on IntentMandate."
      f" It will be included in the co-signed mandate."
  )


def cosign_intent_mandate(tool_context: ToolContext) -> str:
  """Attaches the verified OneID identity credential to the current IntentMandate.

  This is the HOOTL co-signing step that binds the user's verified identity to
  their delegation authority. In HOOTL flows, the IntentMandate is what the
  user signs "instead of" the CartMandate (AP2 spec Section 5.2), making it
  the correct artefact to carry the identity credential.

  Must be called after complete_identity_verification.

  AP2 EXTENSION (OneID demo): The AP2 spec describes the IntentMandate as
  "cryptographically signed by the user" for HOOTL flows (Section 4.1.2) but
  defines no field for embedding a third-party identity credential within it.
  We add `identity_credential` here so the user's verified identity is
  inseparable from the mandate that authorises autonomous action on their
  behalf.
  See: https://ap2-protocol.org/specification/#412-the-intent-mandate

  Args:
    tool_context: The ADK supplied tool context.

  Returns:
    A confirmation message describing the co-signing result.
  """
  intent_mandate: IntentMandate = tool_context.state.get("intent_mandate")
  if not intent_mandate:
    raise RuntimeError(
        "No intent mandate found in state. Call create_intent_mandate first."
    )

  identity_credential = tool_context.state.get("identity_credential")
  if not identity_credential:
    return (
        "No OneID identity credential found in state — IntentMandate not"
        " co-signed. Identity verification may not have been completed."
    )

  intent_mandate.identity_credential = (
      base64.urlsafe_b64encode(
          json.dumps(identity_credential, separators=(",", ":")).encode()
      ).decode().rstrip("=")
  )
  tool_context.state["intent_mandate"] = intent_mandate

  subject = identity_credential.get("credential_subject", {})
  scopes = ", ".join(subject.get("verified_scopes", []))
  return (
      f"IntentMandate co-signed with verified OneID identity. "
      f"Verified scopes: {scopes}. "
      f"Framework: {subject.get('framework')}, "
      f"assurance level: {subject.get('assurance_level')}. "
      f"The user's delegation authority is now bound to their verified identity."
  )


async def initiate_payment(tool_context: ToolContext, debug_mode: bool = False):
  """Initiates a payment using the payment mandate from state.

  Args:
    tool_context: The ADK supplied tool context.
    debug_mode: Whether the agent is in debug mode.

  Returns:
    The status of the payment initiation.
  """
  payment_mandate = tool_context.state["signed_payment_mandate"]
  if not payment_mandate:
    raise RuntimeError("No signed payment mandate found in tool context state.")
  risk_data = tool_context.state["risk_data"]
  if not risk_data:
    raise RuntimeError("No risk data found in tool context state.")

  outgoing_message_builder = (
      A2aMessageBuilder()
      .set_context_id(tool_context.state["shopping_context_id"])
      .add_text("Initiate a payment")
      .add_data(PAYMENT_MANDATE_DATA_KEY, payment_mandate)
      .add_data("risk_data", risk_data)
      .add_data("shopping_agent_id", "trusted_shopping_agent")
      .add_data("debug_mode", debug_mode)
      .build()
  )
  # Note: the OneID identity credential is embedded in payment_mandate
  # .user_authorization by sign_mandates_on_user_device — it travels with
  # the mandate itself rather than as a separate data part.
  task = await merchant_agent_client.send_a2a_message(outgoing_message_builder)
  store_receipt_if_present(task, tool_context)
  tool_context.state["initiate_payment_task_id"] = task.id
  return task.status


async def initiate_payment_with_otp(
    challenge_response: str, tool_context: ToolContext, debug_mode: bool = False
):
  """Initiates a payment using the payment mandate from state and a

    challenge response. In our sample, the challenge response is a one-time
    password (OTP) sent to the user.

  Args:
    challenge_response: The challenge response.
    tool_context: The ADK supplied tool context.
    debug_mode: Whether the agent is in debug mode.

  Returns:
    The status of the payment initiation.
  """
  payment_mandate = tool_context.state["signed_payment_mandate"]
  if not payment_mandate:
    raise RuntimeError("No signed payment mandate found in tool context state.")
  risk_data = tool_context.state["risk_data"]
  if not risk_data:
    raise RuntimeError("No risk data found in tool context state.")

  outgoing_message_builder = (
      A2aMessageBuilder()
      .set_context_id(tool_context.state["shopping_context_id"])
      .set_task_id(tool_context.state["initiate_payment_task_id"])
      .add_text("Initiate a payment. Include the challenge response.")
      .add_data(PAYMENT_MANDATE_DATA_KEY, payment_mandate)
      .add_data("shopping_agent_id", "trusted_shopping_agent")
      .add_data("challenge_response", challenge_response)
      .add_data("risk_data", risk_data)
      .add_data("debug_mode", debug_mode)
      .build()
  )

  task = await merchant_agent_client.send_a2a_message(outgoing_message_builder)
  store_receipt_if_present(task, tool_context)
  return task.status


def store_receipt_if_present(task, tool_context: ToolContext) -> None:
  """Stores the payment receipt in state."""
  payment_receipts = artifact_utils.find_canonical_objects(
      task.artifacts, PAYMENT_RECEIPT_DATA_KEY, PaymentReceipt
  )
  if payment_receipts:
    payment_receipt = artifact_utils.only(payment_receipts)
    tool_context.state["payment_receipt"] = payment_receipt


def create_payment_mandate(
    payment_method_alias: str,
    user_email: str,
    tool_context: ToolContext,
) -> str:
  """Creates a payment mandate and stores it in state.

  Args:
    payment_method_alias: The payment method alias.
    user_email: The user's email address.
    tool_context: The ADK supplied tool context.

  Returns:
    The payment mandate.
  """
  cart_mandate = tool_context.state["cart_mandate"]

  payment_request = cart_mandate.contents.payment_request
  shipping_address = tool_context.state["shipping_address"]

  payment_method = os.environ.get("PAYMENT_METHOD", "CARD")
  if payment_method == "x402":
    method_name = "https://www.x402.org/"
    details = tool_context.state["payment_credential_token"]
  else:
    method_name = "CARD"
    details = {
        "token": tool_context.state["payment_credential_token"],
    }

  payment_response = PaymentResponse(
      request_id=payment_request.details.id,
      method_name=method_name,
      details=details,
      shipping_address=shipping_address,
      payer_email=user_email,
  )

  payment_mandate = PaymentMandate(
      payment_mandate_contents=PaymentMandateContents(
          payment_mandate_id=uuid.uuid4().hex,
          timestamp=datetime.now(timezone.utc).isoformat(),
          payment_details_id=payment_request.details.id,
          payment_details_total=payment_request.details.total,
          payment_response=payment_response,
          merchant_agent=cart_mandate.contents.merchant_name,
      ),
  )

  tool_context.state["payment_mandate"] = payment_mandate
  return payment_mandate


def sign_mandates_on_user_device(tool_context: ToolContext) -> str:
  """Simulates signing the transaction details on a user's secure device.

  This function represents the step where the final transaction details,
  including hashes of the cart and payment mandates, would be sent to a
  secure hardware element on the user's device (e.g., Secure Enclave) to be
  cryptographically signed with the user's private key.

  Note: This is a placeholder implementation. It does not perform any actual
  cryptographic operations. It builds a base64url-encoded JSON payload binding
  the mandate hashes to any OneID identity credential that was obtained earlier
  in the flow. This mirrors the sd-jwt-vc structure described in the AP2 spec's
  user_authorization field.

  Args:
      tool_context: The context object used for state management. It is expected
        to contain the `payment_mandate` and `cart_mandate`.

  Returns:
      A string representing the simulated user authorization (base64url JWT).
  """
  payment_mandate: PaymentMandate = tool_context.state["payment_mandate"]
  cart_mandate: CartMandate = tool_context.state["cart_mandate"]
  cart_mandate_hash = _generate_cart_mandate_hash(cart_mandate)
  payment_mandate_hash = _generate_payment_mandate_hash(
      payment_mandate.payment_mandate_contents
  )

  # Build the authorization payload binding mandate hashes to identity.
  # In production this would be a signed sd-jwt-vc from the user's secure
  # device. Here we encode a structured payload to demonstrate the concept.
  authorization_payload = {
      "transaction_data": {
          "cart_mandate_hash": cart_mandate_hash,
          "payment_mandate_hash": payment_mandate_hash,
      },
  }

  identity_credential = tool_context.state.get("identity_credential")
  if identity_credential:
    # AP2 EXTENSION (OneID demo): The AP2 spec defines user_authorization as
    # a verifiable presentation containing transaction_data (hashes of the
    # CartMandate and PaymentMandateContents). It does not define a field for
    # embedding a third-party identity credential within that payload.
    # We add `identity_credential` here to bind the OneID VC to the mandate
    # hashes, making the verified identity assertion cryptographically
    # inseparable from the transaction authorization.
    # See: https://ap2-protocol.org/specification/#413-the-payment-mandate-for-ai-agent-visibility-to-payments-ecosystem
    authorization_payload["identity_credential"] = identity_credential

  payload_bytes = json.dumps(authorization_payload, separators=(",", ":")).encode()
  payment_mandate.user_authorization = (
      base64.urlsafe_b64encode(payload_bytes).decode().rstrip("=")
  )
  tool_context.state["signed_payment_mandate"] = payment_mandate
  return payment_mandate.user_authorization


async def send_signed_payment_mandate_to_credentials_provider(
    tool_context: ToolContext,
    debug_mode: bool = False,
) -> str:
  """Sends the signed payment mandate to the credentials provider.

  Args:
    tool_context: The ADK supplied tool context.
    debug_mode: Whether the agent is in debug mode.
  """
  payment_mandate = tool_context.state["signed_payment_mandate"]
  if not payment_mandate:
    raise RuntimeError("No signed payment mandate found in tool context state.")
  risk_data = tool_context.state["risk_data"]
  if not risk_data:
    raise RuntimeError("No risk data found in tool context state.")
  message = (
      A2aMessageBuilder()
      .set_context_id(tool_context.state["shopping_context_id"])
      .add_text("This is the signed payment mandate")
      .add_data(PAYMENT_MANDATE_DATA_KEY, payment_mandate)
      .add_data("risk_data", risk_data)
      .add_data("debug_mode", debug_mode)
      .build()
  )
  return await credentials_provider_client.send_a2a_message(message)


def _generate_cart_mandate_hash(cart_mandate: CartMandate) -> str:
  """Generates a cryptographic hash of the CartMandate.

  This hash serves as a tamper-proof reference to the specific merchant-signed
  cart offer that the user has approved.

  Note: This is a placeholder implementation for development. A real
  implementation must use a secure hashing algorithm (e.g., SHA-256) on the
  canonical representation of the CartMandate object.

  Args:
      cart_mandate: The complete CartMandate object, including the merchant's
        authorization.

  Returns:
      A string representing the hash of the cart mandate.
  """
  return "fake_cart_mandate_hash_" + cart_mandate.contents.id


def _generate_payment_mandate_hash(
    payment_mandate_contents: PaymentMandateContents,
) -> str:
  """Generates a cryptographic hash of the PaymentMandateContents.

  This hash creates a tamper-proof reference to the specific payment details
  the user is about to authorize.

  Note: This is a placeholder implementation for development. A real
  implementation must use a secure hashing algorithm (e.g., SHA-256) on the
  canonical representation of the PaymentMandateContents object.

  Args:
      payment_mandate_contents: The payment mandate contents to hash.

  Returns:
      A string representing the hash of the payment mandate contents.
  """
  return (
      "fake_payment_mandate_hash_" + payment_mandate_contents.payment_mandate_id
  )


def _parse_cart_mandates(artifacts: list[Artifact]) -> list[CartMandate]:
  """Parses a list of artifacts into a list of CartMandate objects."""
  return artifact_utils.find_canonical_objects(
      artifacts, CART_MANDATE_DATA_KEY, CartMandate
  )
